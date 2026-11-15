// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Places for unauthenticated connections: a cap over all of them and a cap
//! per source, both at once.
//!
//! A connection to a strict backend takes its place at accept, before its
//! task is spawned, and the place moves into that task. It comes back once:
//! at the connection's first successful login ([`Held::sign_in`]) or when the
//! connection ends, whichever comes first. A source with no place held has no
//! entry, so the table holds at most `global` entries whatever the number of
//! sources seen.
//!
//! The source is the peer's address as the accept reported it
//! ([`source_of`]): nothing the client sends reaches the key. Behind a NAT or
//! a proxy many people share one source; many addresses still share the
//! global cap.
//!
//! Dependency-free: the listener decides who is strict and answers refusals.
//! Under `cfg(loom)` the lock and `Arc` are loom's.

#[cfg(loom)]
use loom::sync::{Arc, Mutex};
#[cfg(not(any(loom, kani)))]
use std::sync::{Arc, Mutex};
// The bounded proofs are single-threaded: their harness supplies the lock.
#[cfg(kani)]
use {crate::kani_lock::Mutex, std::sync::Arc};

use std::collections::HashMap;
use std::hash::Hash;

/// How many unauthenticated connections may be open at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    pub(crate) global: usize,
    pub(crate) per_source: usize,
}

/// Why a connection found no place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    Global,
    Source,
}

/// The key of a connection's source: the accepted peer's address, an
/// IPv4-mapped IPv6 address as its IPv4 one.
pub(crate) fn source_of(peer: std::net::SocketAddr) -> std::net::IpAddr {
    peer.ip().to_canonical()
}

/// Whether one more connection fits, with `total` held across all sources
/// and `at_source` by its own.
pub(crate) fn decide(limits: Limits, total: usize, at_source: usize) -> Result<(), Refused> {
    if total >= limits.global {
        return Err(Refused::Global);
    }
    if at_source >= limits.per_source {
        return Err(Refused::Source);
    }
    Ok(())
}

/// The counts after one place of a source holding `at_source` comes back;
/// a source left at zero loses its entry.
pub(crate) fn released(total: usize, at_source: usize) -> (usize, usize) {
    (total - 1, at_source - 1)
}

pub(crate) struct Gate<S: Copy + Eq + Hash> {
    limits: Limits,
    state: Mutex<State<S>>,
}

struct State<S> {
    total: usize,
    by_source: HashMap<S, usize>,
}

/// One connection's place, given back when dropped.
pub(crate) struct Place<S: Copy + Eq + Hash> {
    gate: Arc<Gate<S>>,
    source: S,
}

impl<S: Copy + Eq + Hash> Gate<S> {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            limits,
            state: Mutex::new(State {
                total: 0,
                by_source: HashMap::new(),
            }),
        }
    }

    pub(crate) fn limits(&self) -> Limits {
        self.limits
    }

    /// A place for one connection from `source`, checked and taken under one
    /// lock: two connections never both take the last place.
    pub(crate) fn admit(gate: &Arc<Self>, source: S) -> Result<Place<S>, Refused> {
        let mut s = gate
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = s.by_source.get(&source).copied().unwrap_or(0);
        decide(gate.limits, s.total, at)?;
        s.total += 1;
        *s.by_source.entry(source).or_insert(0) += 1;
        Ok(Place {
            gate: Arc::clone(gate),
            source,
        })
    }

    fn release(&self, source: S) {
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = s.by_source.get(&source).copied().unwrap_or(0);
        let (total, at) = released(s.total, at);
        s.total = total;
        if at == 0 {
            s.by_source.remove(&source);
        } else {
            s.by_source.insert(source, at);
        }
    }

    /// Places held, and sources holding any.
    pub(crate) fn counts(&self) -> (usize, usize) {
        let s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.total, s.by_source.len())
    }

    /// The table's allocated entries: bounded by the places held at once,
    /// not by the sources ever seen.
    #[cfg(test)]
    fn table_capacity(&self) -> usize {
        self.state.lock().unwrap().by_source.capacity()
    }
}

impl<S: Copy + Eq + Hash> Drop for Place<S> {
    fn drop(&mut self) {
        self.gate.release(self.source);
    }
}

/// A connection's place while it is unauthenticated: given back by its first
/// successful login, or when the connection, which owns this, ends.
pub(crate) struct Held<S: Copy + Eq + Hash>(Mutex<Option<Place<S>>>);

impl<S: Copy + Eq + Hash> Held<S> {
    pub(crate) fn new(place: Place<S>) -> Self {
        Self(Mutex::new(Some(place)))
    }

    /// Give the place back on a successful login: true only the first time.
    /// The place is dropped outside this lock.
    pub(crate) fn sign_in(&self) -> bool {
        let place = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let freed = place.is_some();
        drop(place);
        freed
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

    fn gate(global: usize, per_source: usize) -> Arc<Gate<u32>> {
        Arc::new(Gate::new(Limits { global, per_source }))
    }

    #[test]
    fn a_source_at_its_cap_is_refused_while_another_passes() {
        let g = gate(4, 2);
        let a = [Gate::admit(&g, 1).unwrap(), Gate::admit(&g, 1).unwrap()];
        assert_eq!(Gate::admit(&g, 1).err(), Some(Refused::Source));
        let b = Gate::admit(&g, 2).unwrap();
        assert_eq!(g.counts(), (3, 2));
        drop((a, b));
        assert_eq!(g.counts(), (0, 0));
    }

    #[test]
    fn the_global_cap_refuses_every_source() {
        let g = gate(2, 2);
        let held = [Gate::admit(&g, 1).unwrap(), Gate::admit(&g, 2).unwrap()];
        assert_eq!(Gate::admit(&g, 3).err(), Some(Refused::Global));
        assert_eq!(Gate::admit(&g, 1).err(), Some(Refused::Global));
        drop(held);
        assert!(Gate::admit(&g, 3).is_ok());
    }

    #[test]
    fn a_refusal_takes_nothing() {
        let g = gate(1, 1);
        let held = Gate::admit(&g, 1).unwrap();
        for s in [1, 2] {
            assert!(Gate::admit(&g, s).is_err());
        }
        assert_eq!(g.counts(), (1, 1));
        drop(held);
        assert_eq!(g.counts(), (0, 0));
    }

    #[test]
    fn ipv4_and_its_mapped_ipv6_are_one_source() {
        let g: Arc<Gate<IpAddr>> = Arc::new(Gate::new(Limits {
            global: 8,
            per_source: 1,
        }));
        let v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 1000);
        let mapped = SocketAddr::new(
            IpAddr::V6(Ipv4Addr::new(10, 0, 0, 1).to_ipv6_mapped()),
            2000,
        );
        let held = Gate::admit(&g, source_of(v4)).unwrap();
        assert_eq!(
            Gate::admit(&g, source_of(mapped)).err(),
            Some(Refused::Source)
        );
        let other = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 1000);
        assert!(Gate::admit(&g, source_of(other)).is_ok());
        drop(held);
    }

    #[test]
    fn the_first_sign_in_frees_the_place_and_no_other_does() {
        let g = gate(1, 1);
        let held = Held::new(Gate::admit(&g, 1).unwrap());
        assert!(held.sign_in());
        assert_eq!(g.counts(), (0, 0));
        let other = Gate::admit(&g, 1).unwrap();
        assert!(!held.sign_in(), "a second sign-in gave back a place");
        drop(held);
        assert_eq!(
            g.counts(),
            (1, 1),
            "the signed-in connection's end gave back another's place"
        );
        drop(other);
        assert_eq!(g.counts(), (0, 0));
    }

    #[test]
    fn a_connection_ending_unauthenticated_gives_its_place_back() {
        let g = gate(1, 1);
        drop(Held::new(Gate::admit(&g, 1).unwrap()));
        assert_eq!(g.counts(), (0, 0));
        assert!(Gate::admit(&g, 1).is_ok());
    }

    #[test]
    fn idle_sources_leave_the_table() {
        let g = gate(64, 4);
        for i in 0..10_000u32 {
            drop(Gate::admit(&g, i).unwrap());
        }
        assert_eq!(g.counts(), (0, 0));
        assert!(
            g.table_capacity() <= 16,
            "one source at a time grew the table to {}",
            g.table_capacity()
        );
        for round in 0..100u32 {
            let held: Vec<_> = (0..64)
                .map(|i| Gate::admit(&g, round * 64 + i).unwrap())
                .collect();
            drop(held);
        }
        assert_eq!(g.counts(), (0, 0));
        assert!(
            g.table_capacity() <= 4 * 64,
            "fresh sources grew the table to {}",
            g.table_capacity()
        );
    }

    /// Every sequence of up to five steps (admit or release at either of two
    /// sources, or sign in a held place) on three small limit sets, against
    /// plain counts: caps hold, a refusal is the right one, releases are once.
    #[test]
    fn every_short_sequence_keeps_caps_and_counts() {
        #[derive(Clone, Copy, Debug)]
        enum Op {
            Admit(u32),
            Drop(u32),
            SignIn(u32),
        }
        let ops = [
            Op::Admit(0),
            Op::Admit(1),
            Op::Drop(0),
            Op::Drop(1),
            Op::SignIn(0),
            Op::SignIn(1),
        ];
        let (mut seqs, mut frontier): (Vec<Vec<Op>>, Vec<Vec<Op>>) = (vec![vec![]], vec![vec![]]);
        for _ in 0..5 {
            frontier = frontier
                .iter()
                .flat_map(|s| ops.iter().map(move |o| [&s[..], &[*o]].concat()))
                .collect();
            seqs.extend(frontier.iter().cloned());
        }
        for limits in [(1, 1), (2, 1), (3, 2)] {
            for seq in &seqs {
                let g = gate(limits.0, limits.1);
                // Each held place, and whether its connection signed in.
                let mut held: [Vec<(Held<u32>, bool)>; 2] = [vec![], vec![]];
                let mut live = [0usize; 2];
                for op in seq {
                    match *op {
                        Op::Admit(s) => {
                            let r = Gate::admit(&g, s);
                            let total = live[0] + live[1];
                            let want = if total >= limits.0 {
                                Err(Refused::Global)
                            } else if live[s as usize] >= limits.1 {
                                Err(Refused::Source)
                            } else {
                                Ok(())
                            };
                            assert_eq!(
                                r.as_ref().map(|_| ()).map_err(|e| *e),
                                want,
                                "{limits:?} {seq:?}"
                            );
                            if let Ok(p) = r {
                                held[s as usize].push((Held::new(p), false));
                                live[s as usize] += 1;
                            }
                        }
                        Op::Drop(s) => {
                            if let Some((h, signed)) = held[s as usize].pop() {
                                drop(h);
                                if !signed {
                                    live[s as usize] -= 1;
                                }
                            }
                        }
                        Op::SignIn(s) => {
                            if let Some((h, signed)) = held[s as usize].last_mut() {
                                assert_eq!(h.sign_in(), !*signed, "{limits:?} {seq:?}");
                                if !*signed {
                                    live[s as usize] -= 1;
                                }
                                *signed = true;
                            }
                        }
                    }
                    let sources = live.iter().filter(|n| **n > 0).count();
                    assert_eq!(
                        g.counts(),
                        (live[0] + live[1], sources),
                        "{limits:?} {seq:?}"
                    );
                    assert!(live[0] + live[1] <= limits.0 && live.iter().all(|n| *n <= limits.1));
                }
                drop(held);
                assert_eq!(g.counts(), (0, 0), "{limits:?} {seq:?}");
            }
        }
    }
}
