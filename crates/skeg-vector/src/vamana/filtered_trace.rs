// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Test-only trace of one filtered search, stage by stage, and the pure
//! classifier that checks the trace against a contract and attributes every
//! lost true neighbour to the stage that lost it.
//!
//! The hooks sit on the production path itself (`cfg(test)` only): nothing
//! here re-implements the router or the scorers. A trace is collected on the
//! current thread while a [`Collecting`] guard is alive; outside it the hooks
//! do nothing, and with or without a trace the search returns the same ids
//! and scores.
//!
//! The classifier never asks the engine what is current: it takes a
//! reference map built by the caller from the corpus and the history of
//! accepted operations. It shares only the cosine kernel with the engine:
//! a defect common to that kernel is outside what it can see.
//!
//! A trace is first checked for completeness and coherence between stages;
//! only a trace that passes is attributed. Missing data never becomes a
//! stage of loss.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use super::cosine_f32;

/// What the planner did with the match set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Every match resolved and scored.
    Exact,
    /// The IVF route: only the shortlist is resolved and scored.
    Routed,
    /// Above the scan ceiling, but a match lies outside the base: every
    /// match resolved and scored, the route not taken.
    RoutedFallbackOutsideBase,
}

/// A stage of the search, recorded when the path completes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Event {
    Plan,
    Shortlist,
    Resolve,
    KeepBest,
    Finalists,
    Output,
}

/// The copy the scan consumed for an id. `layer` is "delta", "flushing",
/// "run", "base", or "none" when no copy was found.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CopySeen {
    pub id: u64,
    pub layer: &'static str,
    pub segment: usize,
    pub row: u32,
    pub version: u64,
    pub fingerprint: u64,
}

impl CopySeen {
    fn on_disk(&self) -> bool {
        matches!(self.layer, "run" | "base")
    }
    fn in_memory(&self) -> bool {
        matches!(self.layer, "delta" | "flushing")
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Trace {
    pub events: Vec<Event>,
    pub plan: Option<Plan>,
    pub matches: usize,
    /// Ids the route kept, in order.
    pub shortlist: Option<Vec<u64>>,
    /// One entry per id admitted to scoring: the copy the scorer consumed.
    pub resolved: Vec<CopySeen>,
    /// Disk candidates, by id, before and after the proxy cut.
    pub disk_before: Vec<u64>,
    pub disk_after: Vec<u64>,
    /// How many disk candidates the proxy cut may keep.
    pub keep: usize,
    /// Copies already in memory, which skip the proxy cut.
    pub mem_finalists: Vec<u64>,
    /// Every finalist with its f32 score, before the top-k cut.
    pub f32_scored: Vec<(u64, f32)>,
    pub output: Vec<(u64, f32)>,
}

thread_local!(static CURRENT: RefCell<Option<Trace>> = const { RefCell::new(None) });

/// Collecting on this thread for as long as it lives. Dropped without
/// [`Collecting::finish`] - an error, a panic - it discards the trace, so
/// the next search on the thread is not recorded into it.
///
/// Neither `Send` nor `Sync`: the trace lives in a thread-local, and a guard
/// moved to another thread would discard that thread's trace and leave its
/// own running. The marker makes such a move a compile error.
pub(crate) struct Collecting(std::marker::PhantomData<*const ()>);

// Compiles only while `Collecting` is neither `Send` nor `Sync`: were it
// either, the item below would resolve two ways and the build would fail.
// Rust 1.88 does not count the uses inside the `const _` as uses.
#[allow(dead_code)]
trait AmbiguousIfSend<A> {
    fn check() {}
}
impl<T: ?Sized> AmbiguousIfSend<()> for T {}
impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
#[allow(dead_code)]
trait AmbiguousIfSync<A> {
    fn check() {}
}
impl<T: ?Sized> AmbiguousIfSync<()> for T {}
impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}
const _: fn() = || {
    <Collecting as AmbiguousIfSend<_>>::check();
    <Collecting as AmbiguousIfSync<_>>::check();
};

/// Start collecting one search. Refuses to nest: one trace, one search.
pub(crate) fn start() -> Collecting {
    CURRENT.with(|c| {
        let mut c = c.borrow_mut();
        assert!(
            c.is_none(),
            "a trace is already being collected on this thread"
        );
        *c = Some(Trace::default());
    });
    Collecting(std::marker::PhantomData)
}

impl Collecting {
    pub(crate) fn finish(self) -> Trace {
        CURRENT
            .with(|c| c.borrow_mut().take())
            .expect("the trace being collected")
    }
}

impl Drop for Collecting {
    fn drop(&mut self) {
        CURRENT.with(|c| c.borrow_mut().take());
    }
}

/// Record into the trace, if one is being collected.
pub(crate) fn record(f: impl FnOnce(&mut Trace)) {
    CURRENT.with(|c| {
        if let Some(t) = c.borrow_mut().as_mut() {
            f(t);
        }
    });
}

/// Is a trace being collected? Lets a hook skip work it would only record.
pub(crate) fn active() -> bool {
    CURRENT.with(|c| c.borrow().is_some())
}

/// FNV-1a over the f32 bit patterns: two vectors with the same version and
/// different values do not share it.
pub(crate) fn fingerprint(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The stage that lost a true neighbour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Stage {
    /// Left out of the route's shortlist.
    Routing,
    /// Resolved to no copy, or to a copy that is not the current one.
    Resolution,
    /// A disk candidate cut by the proxy.
    Proxy,
    /// Scored in f32 among the finalists and still not in the output: score,
    /// tie or dedup to check, never an ordinary ANN loss.
    Finalist,
    Unattributed,
}

/// The reference state: every live id with its version and vector.
pub(crate) struct Reference {
    pub live: HashMap<u64, (u64, Vec<f32>)>,
}

impl Reference {
    /// A digest of the logical state, to prove two checkpoints saw the same.
    pub(crate) fn digest(&self, matches: &[u64]) -> u64 {
        let mut ids: Vec<&u64> = self.live.keys().collect();
        ids.sort_unstable();
        let mut h = fingerprint(&[]);
        for id in ids {
            let (ver, v) = &self.live[id];
            h ^= id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ver.rotate_left(17) ^ fingerprint(v);
            h = h.rotate_left(5).wrapping_mul(0x0100_0000_01b3);
        }
        for m in matches {
            h ^= m.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            h = h.rotate_left(7);
        }
        h
    }
}

#[derive(Debug, Default)]
pub(crate) struct Verdict {
    /// The exact top-k over the current matches, by score then id.
    pub truth: Vec<u64>,
    /// Filled only for a trace that passed the structural checks.
    pub lost: Vec<(u64, Stage)>,
    /// Ids lost from a shortlist whose current copy the base does not hold:
    /// a suspect of stale routing, not a proof of it.
    pub stale_routing_suspects: Vec<u64>,
    /// Correctness axis, independent of the losses: a consumed copy that is
    /// not the current one (returned or not); an output that is not the
    /// top-k of the finalists, or holds a non-live id; a score, finalist or
    /// returned, that is not finite or not the current vector's.
    pub copy_errors: Vec<String>,
    pub output_errors: Vec<String>,
    pub score_errors: Vec<String>,
    /// Why the trace cannot be trusted; empty for a usable verdict.
    pub invalid: Vec<String>,
}

impl Verdict {
    /// No correctness error and a trusted attribution.
    pub(crate) fn clean(&self) -> bool {
        self.invalid.is_empty()
            && self.copy_errors.is_empty()
            && self.output_errors.is_empty()
            && self.score_errors.is_empty()
    }
}

/// Duplicates in a list of ids, by name, before it becomes a set.
fn duplicates(ids: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut seen = HashSet::new();
    ids.into_iter().filter(|id| !seen.insert(*id)).collect()
}

fn same_set(a: &HashSet<u64>, b: &HashSet<u64>, what: &str, out: &mut Vec<String>) {
    if a != b {
        let mut extra: Vec<&u64> = a.difference(b).collect();
        let mut missing: Vec<&u64> = b.difference(a).collect();
        extra.sort_unstable();
        missing.sort_unstable();
        out.push(format!("{what}: extra {extra:?}, missing {missing:?}"));
    }
}

/// Check one traced search against its contract and attribute its losses.
/// `superseded`: live ids whose current copy the base does not hold (written
/// since the base was built) - not every id ever overwritten: after a fold
/// the base holds them all again.
pub(crate) fn classify(
    trace: &Trace,
    reference: &Reference,
    matches: &[u64],
    query: &[f32],
    k: usize,
    tolerance: f32,
    superseded: &HashSet<u64>,
) -> Verdict {
    let mut v = Verdict::default();
    let inv = &mut v.invalid;

    // --- Inputs.
    if !tolerance.is_finite() || tolerance < 0.0 {
        inv.push(format!(
            "tolerance {tolerance} is not a finite non-negative number"
        ));
    }
    if !duplicates(matches.iter().copied()).is_empty() {
        inv.push("duplicate matches".into());
    }
    if trace.matches != matches.len() {
        inv.push(format!(
            "trace saw {} matches, reference has {}",
            trace.matches,
            matches.len()
        ));
    }
    let match_set: HashSet<u64> = matches.iter().copied().collect();

    // --- Events: each once, in the order of the plan.
    let order: Vec<Event> = match trace.plan {
        Some(Plan::Routed) => vec![
            Event::Plan,
            Event::Shortlist,
            Event::Resolve,
            Event::KeepBest,
            Event::Finalists,
            Event::Output,
        ],
        Some(Plan::Exact | Plan::RoutedFallbackOutsideBase) => {
            vec![
                Event::Plan,
                Event::Resolve,
                Event::KeepBest,
                Event::Finalists,
                Event::Output,
            ]
        }
        None => {
            inv.push("no plan recorded".into());
            Vec::new()
        }
    };
    if trace.plan.is_some() && trace.events != order {
        inv.push(format!(
            "events {:?}, the plan requires {order:?}",
            trace.events
        ));
    }

    // --- The ids admitted to scoring, and their resolution.
    let admitted: HashSet<u64> = match (trace.plan, &trace.shortlist) {
        (Some(Plan::Routed), Some(short)) => {
            if !duplicates(short.iter().copied()).is_empty() {
                inv.push("duplicate ids in the shortlist".into());
            }
            let outside: Vec<&u64> = short.iter().filter(|id| !match_set.contains(id)).collect();
            if !outside.is_empty() {
                inv.push(format!("shortlist ids outside the matches: {outside:?}"));
            }
            short.iter().copied().collect()
        }
        (Some(Plan::Routed), None) => {
            inv.push("routed plan without a shortlist".into());
            HashSet::new()
        }
        (_, Some(_)) => {
            inv.push("a shortlist without a routed plan".into());
            HashSet::new()
        }
        (_, None) => match_set.clone(),
    };
    let dup = duplicates(trace.resolved.iter().map(|c| c.id));
    if !dup.is_empty() {
        inv.push(format!("ids resolved more than once: {dup:?}"));
    }
    let resolved: HashMap<u64, &CopySeen> = trace.resolved.iter().map(|c| (c.id, c)).collect();
    same_set(
        &resolved.keys().copied().collect(),
        &admitted,
        "resolved vs admitted",
        inv,
    );

    // --- Conservation between stages.
    let before: HashSet<u64> = trace.disk_before.iter().copied().collect();
    let after: HashSet<u64> = trace.disk_after.iter().copied().collect();
    let mem: HashSet<u64> = trace.mem_finalists.iter().copied().collect();
    let finalists: HashSet<u64> = trace.f32_scored.iter().map(|&(id, _)| id).collect();
    for (what, list) in [
        ("disk candidates", &trace.disk_before),
        ("kept candidates", &trace.disk_after),
        ("memory finalists", &trace.mem_finalists),
    ] {
        let d = duplicates(list.iter().copied());
        if !d.is_empty() {
            inv.push(format!("duplicate {what}: {d:?}"));
        }
    }
    let d = duplicates(trace.f32_scored.iter().map(|&(id, _)| id));
    if !d.is_empty() {
        inv.push(format!("duplicate f32 finalists: {d:?}"));
    }
    let disk_copies: HashSet<u64> = trace
        .resolved
        .iter()
        .filter(|c| c.on_disk())
        .map(|c| c.id)
        .collect();
    let mem_copies: HashSet<u64> = trace
        .resolved
        .iter()
        .filter(|c| c.in_memory())
        .map(|c| c.id)
        .collect();
    same_set(&before, &disk_copies, "disk candidates vs disk copies", inv);
    same_set(&mem, &mem_copies, "memory finalists vs memory copies", inv);
    if !after.is_subset(&before) {
        inv.push("kept candidates that were never candidates".into());
    }
    if trace.keep == 0 {
        inv.push("no proxy budget recorded".into());
    } else if trace.disk_after.len() != trace.disk_before.len().min(trace.keep) {
        inv.push(format!(
            "proxy kept {} of {} with a budget of {}",
            trace.disk_after.len(),
            trace.disk_before.len(),
            trace.keep
        ));
    }
    same_set(
        &finalists,
        &after.union(&mem).copied().collect(),
        "f32 finalists vs kept candidates and memory finalists",
        inv,
    );

    // --- Truth, from the reference only.
    let mut scored: Vec<(f32, u64)> = matches
        .iter()
        .filter_map(|id| {
            reference
                .live
                .get(id)
                .map(|(_, vec)| (cosine_f32(query, vec), *id))
        })
        .collect();
    if scored.iter().any(|(s, _)| !s.is_finite()) {
        v.invalid.push("non-finite truth score".into());
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    v.truth = scored.iter().take(k).map(|&(_, id)| id).collect();

    // --- Correctness: copies.
    let current = |c: &CopySeen| match reference.live.get(&c.id) {
        Some((ver, vec)) => {
            c.layer != "none" && c.version == *ver && c.fingerprint == fingerprint(vec)
        }
        None => c.layer == "none",
    };
    for c in &trace.resolved {
        if !current(c) {
            let want = reference
                .live
                .get(&c.id)
                .map_or("deleted".to_string(), |(ver, _)| format!("v{ver}"));
            v.copy_errors.push(format!(
                "{}: consumed {} v{}, current is {want}",
                c.id, c.layer, c.version
            ));
        }
    }
    // --- Correctness: every f32 score, finalists included.
    for &(id, s) in &trace.f32_scored {
        if !s.is_finite() {
            v.score_errors
                .push(format!("{id}: non-finite finalist score {s}"));
        } else if let (Some(c), Some((_, vec))) = (resolved.get(&id), reference.live.get(&id)) {
            let want = cosine_f32(query, vec);
            if current(c) && (s - want).abs() > tolerance {
                v.score_errors.push(format!(
                    "{id}: finalist scored {s}, current vector gives {want}"
                ));
            }
        }
    }
    // --- Correctness: the output is the top-k of the finalists.
    let d = duplicates(trace.output.iter().map(|&(id, _)| id));
    if !d.is_empty() {
        v.output_errors.push(format!("duplicate output ids: {d:?}"));
    }
    if trace.output.len() != k.min(trace.f32_scored.len()) {
        v.output_errors.push(format!(
            "{} results, want {}",
            trace.output.len(),
            k.min(trace.f32_scored.len())
        ));
    }
    let f32_score: HashMap<u64, f32> = trace.f32_scored.iter().copied().collect();
    for &(id, s) in &trace.output {
        if !s.is_finite() {
            v.score_errors
                .push(format!("{id}: non-finite output score {s}"));
        }
        if !match_set.contains(&id) || !reference.live.contains_key(&id) {
            v.output_errors
                .push(format!("{id}: returned but not a live match"));
        }
        if f32_score.get(&id).map(|f| f.to_bits()) != Some(s.to_bits()) {
            v.output_errors.push(format!(
                "{id}: output score {s} is not its finalist score {:?}",
                f32_score.get(&id)
            ));
        }
    }
    let ordered = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if trace
        .output
        .windows(2)
        .any(|w| ordered(&w[0], &w[1]) == std::cmp::Ordering::Greater)
    {
        v.output_errors
            .push("output not ordered by score then id".into());
    }
    let mut top = trace.f32_scored.clone();
    top.sort_by(ordered);
    top.truncate(k);
    let top_ids: Vec<u64> = top.iter().map(|&(id, _)| id).collect();
    let out_ids: Vec<u64> = trace.output.iter().map(|&(id, _)| id).collect();
    if top_ids != out_ids {
        v.output_errors.push(format!(
            "output {out_ids:?} is not the top-{k} of the finalists {top_ids:?}"
        ));
    }

    // --- Attribution, only for a trace that passed.
    if !v.invalid.is_empty() {
        return v;
    }
    let out: HashSet<u64> = out_ids.iter().copied().collect();
    for &g in v.truth.iter().filter(|g| !out.contains(g)) {
        let stage = if !admitted.contains(&g) {
            // Complete traces admit every match except under a route.
            if superseded.contains(&g) {
                v.stale_routing_suspects.push(g);
            }
            Stage::Routing
        } else if !current(resolved[&g]) {
            Stage::Resolution
        } else if before.contains(&g) && !after.contains(&g) {
            Stage::Proxy
        } else if finalists.contains(&g) {
            Stage::Finalist
        } else {
            Stage::Unattributed
        };
        if stage == Stage::Unattributed {
            v.invalid.push(format!("{g}: lost at no observable stage"));
        }
        v.lost.push((g, stage));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vecs() -> HashMap<u64, Vec<f32>> {
        (0..6_u64)
            .map(|i| (i, vec![1.0, i as f32 * 0.1, 0.0, 0.0]))
            .collect()
    }

    fn reference() -> Reference {
        Reference {
            live: vecs().into_iter().map(|(id, v)| (id, (1, v))).collect(),
        }
    }

    /// The copy of `id` as the reference holds it; an id it does not hold
    /// gets a fingerprint of nothing.
    fn seen(id: u64, layer: &'static str) -> CopySeen {
        let fp = vecs().get(&id).map_or(0, |v| fingerprint(v));
        CopySeen {
            id,
            layer,
            segment: 0,
            row: id as u32,
            version: 1,
            fingerprint: fp,
        }
    }

    fn q() -> Vec<f32> {
        vec![1.0, 0.0, 0.0, 0.0]
    }

    fn score(id: u64) -> f32 {
        cosine_f32(&q(), &vecs()[&id])
    }

    /// A clean exact trace, k = 2, budget 6: every match resolved on disk,
    /// all kept, the output the true top-2.
    fn exact() -> Trace {
        let mut s: Vec<(u64, f32)> = (0..6).map(|id| (id, score(id))).collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Trace {
            events: vec![
                Event::Plan,
                Event::Resolve,
                Event::KeepBest,
                Event::Finalists,
                Event::Output,
            ],
            plan: Some(Plan::Exact),
            matches: 6,
            shortlist: None,
            resolved: (0..6).map(|id| seen(id, "base")).collect(),
            disk_before: (0..6).collect(),
            disk_after: (0..6).collect(),
            keep: 6,
            mem_finalists: vec![],
            f32_scored: s.clone(),
            output: s[..2].to_vec(),
        }
    }

    /// A clean routed trace: the shortlist leaves id 0 (the true best) out.
    fn routed() -> Trace {
        let mut t = exact();
        t.plan = Some(Plan::Routed);
        t.events.insert(1, Event::Shortlist);
        t.shortlist = Some((1..6).collect());
        t.resolved.retain(|c| c.id != 0);
        t.disk_before.retain(|&id| id != 0);
        t.disk_after.retain(|&id| id != 0);
        t.f32_scored.retain(|&(id, _)| id != 0);
        t.output = t.f32_scored[..2].to_vec();
        t
    }

    fn run_with(t: &Trace, tolerance: f32, superseded: &HashSet<u64>) -> Verdict {
        classify(
            t,
            &reference(),
            &(0..6).collect::<Vec<_>>(),
            &q(),
            2,
            tolerance,
            superseded,
        )
    }

    fn run(t: &Trace) -> Verdict {
        run_with(t, 1e-5, &HashSet::new())
    }

    #[test]
    fn clean_traces_are_accepted() {
        let v = run(&exact());
        assert!(v.clean() && v.lost.is_empty(), "{v:?}");
        assert_eq!(v.truth, vec![0, 1]);
        let v = run(&routed());
        assert!(v.clean(), "{v:?}");
        assert_eq!(v.lost, vec![(0, Stage::Routing)]);
    }

    /// Every alteration is refused, each for its own reason. The first six
    /// are the ones found accepted by the classifier's first version.
    #[test]
    fn altered_traces_are_refused() {
        type Alter = fn(&mut Trace);
        let cases: &[(&str, Alter)] = &[
            ("missing resolved data", |t| t.resolved.clear()),
            ("routed event without shortlist", |t| {
                t.plan = Some(Plan::Routed);
                t.events.insert(1, Event::Shortlist);
            }),
            ("NaN output score", |t| t.output[0].1 = f32::NAN),
            ("duplicate output beyond k", |t| t.output.push(t.output[0])),
            ("wrong output order", |t| t.output.reverse()),
            ("wrong finalist score", |t| t.f32_scored[3].1 = 2.0),
            ("one resolution missing", |t| {
                t.resolved.retain(|c| c.id != 5);
            }),
            ("an id resolved twice", |t| t.resolved.push(seen(3, "base"))),
            ("a resolved id never admitted", |t| {
                t.resolved.push(seen(9, "base"))
            }),
            ("event twice", |t| t.events.push(Event::Output)),
            ("events out of order", |t| t.events.swap(1, 2)),
            ("no plan", |t| t.plan = None),
            ("a shortlist without a route", |t| {
                t.shortlist = Some(vec![1])
            }),
            ("wrong match count", |t| t.matches = 5),
            ("disk candidate without a disk copy", |t| {
                t.disk_before.push(9)
            }),
            ("disk copy never a candidate", |t| {
                t.disk_before.retain(|&id| id != 5);
                t.disk_after.retain(|&id| id != 5);
                t.f32_scored.retain(|&(id, _)| id != 5);
            }),
            ("kept but never a candidate", |t| t.disk_after.push(9)),
            ("proxy kept fewer than its budget", |t| {
                t.disk_after.pop();
            }),
            ("no proxy budget", |t| t.keep = 0),
            ("memory finalist without a memory copy", |t| {
                t.mem_finalists.push(3)
            }),
            ("finalist never kept", |t| t.f32_scored.push((9, 0.1))),
            ("kept candidate never scored", |t| {
                t.f32_scored.retain(|&(id, _)| id != 5);
            }),
            ("duplicate finalist", |t| t.f32_scored.push(t.f32_scored[4])),
            ("infinite finalist score", |t| {
                t.f32_scored[4].1 = f32::INFINITY
            }),
            ("output score differs from its finalist", |t| {
                t.output[1].1 -= 1e-3
            }),
            ("output shorter than k", |t| {
                t.output.pop();
            }),
            ("output is not the top of the finalists", |t| {
                t.output[1] = t.f32_scored[3]
            }),
            ("returned id not a match", |t| t.output[1].0 = 99),
            ("stale copy consumed", |t| t.resolved[2].fingerprint ^= 1),
            ("a deleted id resolved to a copy", |_| {}),
        ];
        for (name, alter) in cases {
            let mut t = exact();
            alter(&mut t);
            let v = if *name == "a deleted id resolved to a copy" {
                let mut r = reference();
                r.live.remove(&4);
                classify(
                    &t,
                    &r,
                    &(0..6).collect::<Vec<_>>(),
                    &q(),
                    2,
                    1e-5,
                    &HashSet::new(),
                )
            } else {
                run(&t)
            };
            assert!(!v.clean(), "{name}: accepted: {v:?}");
        }
    }

    #[test]
    fn a_tolerance_that_is_not_a_finite_non_negative_number_is_refused() {
        for tol in [f32::NAN, -1e-5, f32::INFINITY] {
            assert!(
                !run_with(&exact(), tol, &HashSet::new()).invalid.is_empty(),
                "{tol}"
            );
        }
    }

    #[test]
    fn a_stale_copy_is_an_error_even_when_its_id_is_returned() {
        let mut t = exact();
        t.resolved[0].fingerprint ^= 1;
        let v = run(&t);
        assert!(v.lost.is_empty(), "{v:?}");
        assert_eq!(v.copy_errors.len(), 1, "{v:?}");
    }

    /// Each stage of a coherent trace is named where the neighbour was lost.
    #[test]
    fn each_stage_is_named_where_the_neighbour_was_lost() {
        // Routing: the clean routed trace.
        assert_eq!(run(&routed()).lost, vec![(0, Stage::Routing)]);
        // Proxy: id 0 cut, budget 5.
        let mut t = exact();
        t.keep = 5;
        t.disk_after.retain(|&id| id != 0);
        t.f32_scored.retain(|&(id, _)| id != 0);
        t.output = t.f32_scored[..2].to_vec();
        let v = run(&t);
        assert!(v.clean(), "{v:?}");
        assert_eq!(v.lost, vec![(0, Stage::Proxy)]);
        // Resolution: id 0 consumed as no copy; the output is coherent with it.
        let mut t = exact();
        t.resolved[0].layer = "none";
        t.disk_before.retain(|&id| id != 0);
        t.disk_after.retain(|&id| id != 0);
        t.f32_scored.retain(|&(id, _)| id != 0);
        t.output = t.f32_scored[..2].to_vec();
        let v = run(&t);
        assert_eq!(v.lost, vec![(0, Stage::Resolution)], "{v:?}");
        assert_eq!(v.copy_errors.len(), 1);
    }

    #[test]
    fn a_stale_routing_suspect_is_only_flagged_for_an_overwritten_id() {
        assert!(run(&routed()).stale_routing_suspects.is_empty());
        let v = run_with(&routed(), 1e-5, &HashSet::from([0]));
        assert_eq!(v.stale_routing_suspects, vec![0]);
    }

    #[test]
    fn the_guard_refuses_nesting_and_discards_on_drop() {
        {
            let _g = start();
            record(|t| t.matches = 7);
        }
        assert!(!active(), "a dropped guard left its trace");
        let g = start();
        assert!(
            std::panic::catch_unwind(start).is_err(),
            "a nested trace was accepted"
        );
        assert_eq!(g.finish().matches, 0);
    }
}

/// The probe on the real engine, on small states whose outcome is known.
#[cfg(test)]
mod fixtures {
    use std::collections::HashMap;
    use std::path::Path;

    use super::*;
    use crate::vamana::ref_model::Model;
    use crate::vamana::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

    const DIM: usize = 8;

    fn noise(id: u64) -> f32 {
        ((id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 1e-3
    }

    fn at_angle(theta: f32, id: u64) -> Vec<f32> {
        let mut v = vec![theta.cos(), theta.sin(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        v[2 + (id % 6) as usize] = noise(id);
        v
    }

    fn build(dir: &Path, rows: &[(u64, Vec<f32>)]) -> DiskVamanaIndex {
        let ids: Vec<u64> = rows.iter().map(|(id, _)| *id).collect();
        let vectors: Vec<f32> = rows.iter().flat_map(|(_, v)| v.iter().copied()).collect();
        VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
            .save(dir)
            .unwrap();
        let mut idx = DiskVamanaIndex::open(dir).unwrap();
        idx.set_auto_flush(false);
        idx
    }

    /// One traced search, and the same search untraced: the probe must not
    /// change what it returns.
    fn traced(
        idx: &DiskVamanaIndex,
        q: &[f32],
        s: &[u64],
        k: usize,
        rerank: usize,
    ) -> (Vec<(u64, f32)>, Trace) {
        let plain = idx.search_filtered_hybrid_stats(q, s, k, rerank).unwrap().0;
        let guard = start();
        let hits = idx.search_filtered_hybrid_stats(q, s, k, rerank).unwrap().0;
        let trace = guard.finish();
        assert_eq!(plain, hits, "the probe changed the results");
        (hits, trace)
    }

    fn usable(v: &Verdict, what: &str) {
        assert!(v.clean(), "{what}: {v:?}");
    }

    fn small() -> Vec<(u64, Vec<f32>)> {
        (0..64_u64)
            .map(|id| (id, at_angle(id as f32 * 0.09, id)))
            .collect()
    }

    /// Fixtures 1 and 6: a row only in a flush in flight, a stale base copy,
    /// a tie between the delta and the flush buffer. The same logical state
    /// is checked with the flush parked, then finished into a run: same
    /// reference digest, no copy error in either, different physical paths.
    #[test]
    fn copies_in_flight_and_after_the_flush_are_the_current_ones() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rows = small();
        let mut idx = build(&tmp.path().join("v"), &rows);
        let mut m = Model::new(rows.iter().cloned());
        m.insert(&mut idx, 9000, &at_angle(1.0, 9000), 5);
        m.insert(&mut idx, 3, &at_angle(2.0, 3), 7);
        m.insert(&mut idx, 4, &at_angle(2.5, 4), 9);
        let job = idx.flush_begin().unwrap().unwrap();
        m.insert(&mut idx, 4, &at_angle(2.6, 4), 9); // tie: the later write wins
        m.delete(&mut idx, 28, 3); // a base row near the query, deleted in flight
        let s: Vec<u64> = (0..64).chain([9000]).collect();
        let q = at_angle(2.55, 77);
        let (_, parked) = traced(&idx, &q, &s, 10, 64);
        let digest = m.reference().digest(&s);
        let v = classify(&parked, &m.reference(), &s, &q, 10, 1e-4, &m.superseded);
        usable(&v, "flush parked");
        assert!(v.lost.is_empty(), "flush parked: {:?}", v.lost);
        let layers: HashMap<u64, &str> = parked.resolved.iter().map(|c| (c.id, c.layer)).collect();
        assert_eq!(
            (layers[&9000], layers[&3], layers[&4], layers[&28]),
            ("flushing", "flushing", "delta", "none"),
            "fixture: the physical state"
        );
        idx.flush_finish(job.build(&tmp.path().join("v")).unwrap())
            .unwrap()
            .expect_clean();
        let (_, finished) = traced(&idx, &q, &s, 10, 64);
        assert_eq!(m.reference().digest(&s), digest, "the logical state moved");
        let v = classify(&finished, &m.reference(), &s, &q, 10, 1e-4, &m.superseded);
        usable(&v, "flush finished");
        let layers: HashMap<u64, &str> =
            finished.resolved.iter().map(|c| (c.id, c.layer)).collect();
        assert_eq!(
            (layers[&9000], layers[&3]),
            ("run", "run"),
            "fixture: the physical state after the finish"
        );
    }

    /// Fixture 3: a disk candidate cut by the proxy is a proxy loss; a copy
    /// already in memory skips that cut, as in production. The rerank budget
    /// is one: among near-identical rows the proxy keeps one; the seed is
    /// searched until the true best is the one it drops.
    #[test]
    fn a_candidate_cut_by_the_proxy_is_a_proxy_loss_and_memory_copies_skip_the_cut() {
        let mut found = false;
        for seed in 0..40_u64 {
            let tmp = tempfile::TempDir::new().unwrap();
            let rows: Vec<(u64, Vec<f32>)> = (0..64_u64)
                .map(|id| {
                    (
                        id,
                        at_angle(0.3 + (id + seed * 64) as f32 * 1e-4, id + seed * 1000),
                    )
                })
                .collect();
            let mut idx = build(&tmp.path().join("v"), &rows);
            let mut m = Model::new(rows.iter().cloned());
            m.insert(&mut idx, 5000, &at_angle(0.9, 5000), 1);
            let s: Vec<u64> = (0..64).chain([5000]).collect();
            let q = at_angle(0.3 + (32 + seed * 64) as f32 * 1e-4, 1);
            let (_, t) = traced(&idx, &q, &s, 1, 1);
            let v = classify(&t, &m.reference(), &s, &q, 1, 1e-4, &m.superseded);
            usable(&v, "proxy fixture");
            assert!(
                t.mem_finalists.contains(&5000) && t.f32_scored.iter().any(|&(id, _)| id == 5000),
                "a memory copy was cut with the disk candidates"
            );
            if v.lost.iter().any(|&(_, st)| st == Stage::Proxy) {
                assert!(
                    v.lost.iter().all(|&(_, st)| st == Stage::Proxy),
                    "{:?}",
                    v.lost
                );
                found = true;
                break;
            }
        }
        assert!(
            found,
            "fixture: no seed where the proxy dropped the true best"
        );
    }

    /// Fixture 4: with every finalist scored in f32, the output is their
    /// exact top-k: nothing lost at the finalist stage, scores match.
    #[test]
    fn the_output_is_the_top_of_the_f32_finalists() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rows = small();
        let idx = build(&tmp.path().join("v"), &rows);
        let m = Model::new(rows.iter().cloned());
        let s: Vec<u64> = (0..64).collect();
        let q = at_angle(1.0, 3);
        let (_, t) = traced(&idx, &q, &s, 5, 64);
        let v = classify(&t, &m.reference(), &s, &q, 5, 1e-4, &m.superseded);
        usable(&v, "finalists");
        assert!(
            v.lost.iter().all(|&(_, st)| st != Stage::Finalist),
            "{:?}",
            v.lost
        );
        let mut top = t.f32_scored.clone();
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        top.truncate(5);
        assert_eq!(t.output, top);
    }

    /// The probe on the folded fast path (no write since the build): every
    /// `traced` call also checks the results against an untraced search.
    #[test]
    fn the_folded_path_is_traced_complete() {
        let tmp = tempfile::TempDir::new().unwrap();
        let rows = small();
        let idx = build(&tmp.path().join("v"), &rows);
        let m = Model::new(rows.iter().cloned());
        // A match the index does not hold: resolved to no copy, not skipped.
        let s: Vec<u64> = (0..64).chain([123_456]).collect();
        for q in [at_angle(2.0, 1), at_angle(0.5, 2)] {
            let (_, t) = traced(&idx, &q, &s, 10, 64);
            assert_eq!(t.plan, Some(Plan::Exact));
            usable(
                &classify(&t, &m.reference(), &s, &q, 10, 1e-4, &m.superseded),
                "folded",
            );
        }
    }

    /// Two angular clusters, more matches than the exact-scan ceiling, a
    /// router of two cells. The true nearest neighbour `p` sits across the
    /// cell boundary from the query.
    fn routed_fixture(dir: &Path) -> (DiskVamanaIndex, Model, Vec<f32>) {
        let mut rows: Vec<(u64, Vec<f32>)> = Vec::new();
        for i in 0..6_600_u64 {
            rows.push((i, at_angle(-0.3 + 0.6 * i as f32 / 6_600.0, i)));
            rows.push((
                10_000 + i,
                at_angle(0.7 + 0.6 * i as f32 / 6_600.0, 10_000 + i),
            ));
        }
        rows.push((99_999, at_angle(0.52, 99_999)));
        let mut idx = build(dir, &rows);
        idx.build_ivf(2, 10).unwrap().expect_clean();
        let m = Model::new(rows.iter().cloned());
        (idx, m, at_angle(0.46, 7))
    }

    /// Fixtures 2 and 5: a neighbour whose cell the route did not reach is a
    /// routing loss, never a proxy one; a match outside the base makes the
    /// search scan every match, and nothing is attributed to routing.
    #[test]
    fn routing_losses_and_the_outside_base_fallback_are_told_apart() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut m, q) = routed_fixture(&tmp.path().join("v"));
        let s: Vec<u64> = {
            let mut s: Vec<u64> = m.live.keys().copied().collect();
            s.sort_unstable();
            s
        };
        let (_, t) = traced(&idx, &q, &s, 10, 64);
        assert_eq!(t.plan, Some(Plan::Routed), "fixture: the route must run");
        assert!(
            !t.shortlist.as_ref().unwrap().contains(&99_999),
            "fixture: p must be outside the probed cells"
        );
        let v = classify(&t, &m.reference(), &s, &q, 10, 1e-4, &m.superseded);
        usable(&v, "routed");
        assert!(v.lost.contains(&(99_999, Stage::Routing)), "{:?}", v.lost);
        assert!(
            v.lost.iter().all(|&(_, st)| st == Stage::Routing),
            "a routing loss was blamed elsewhere: {:?}",
            v.lost
        );
        assert!(
            v.stale_routing_suspects.is_empty(),
            "p was never overwritten"
        );

        m.insert(&mut idx, 777_777, &at_angle(0.46, 777_777), 1);
        let mut s2 = s.clone();
        s2.push(777_777);
        let (_, t) = traced(&idx, &q, &s2, 10, 64);
        assert_eq!(t.plan, Some(Plan::RoutedFallbackOutsideBase));
        assert!(t.shortlist.is_none());
        let v = classify(&t, &m.reference(), &s2, &q, 10, 1e-4, &m.superseded);
        usable(&v, "fallback");
        assert!(
            v.lost.iter().all(|&(_, st)| st != Stage::Routing)
                && v.stale_routing_suspects.is_empty(),
            "{:?}",
            v.lost
        );
    }
}
