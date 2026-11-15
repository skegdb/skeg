// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Which copy of an id is current: the one rule every read path shares.
//!
//! The layers, newest first: the delta, the rows an in-flight flush holds,
//! the runs newest first, the base. A tombstone means the id's latest
//! operation was a delete: no copy is current, whatever the older layers
//! still hold. Every write lands in the delta, a flush moves the delta into
//! its buffer and then into a run, a fold moves runs into the base: a newer
//! layer never holds an older version of an id than an older layer does.
//!
//! Pure over its probes: each layer is asked in that order, and only until
//! one answers, so a caller pays for the layers above the answer and no
//! more. The rule can be checked on its own, and every caller asks it
//! instead of restating it.

/// The current copy of an id, and the layer it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Copy<D, F, R, B> {
    Delta(D),
    Flushing(F),
    /// From the newest run holding the id.
    Run(R),
    Base(B),
}

/// The current copy of an id. `tombstoned` is asked first; each probe after
/// it only if every layer above it holds nothing. `None`: deleted, or held
/// nowhere.
pub(super) fn newest<D, F, R, B>(
    tombstoned: impl FnOnce() -> bool,
    delta: impl FnOnce() -> Option<D>,
    flushing: impl FnOnce() -> Option<F>,
    newest_run: impl FnOnce() -> Option<R>,
    base: impl FnOnce() -> Option<B>,
) -> Option<Copy<D, F, R, B>> {
    if tombstoned() {
        return None;
    }
    if let Some(d) = delta() {
        return Some(Copy::Delta(d));
    }
    if let Some(f) = flushing() {
        return Some(Copy::Flushing(f));
    }
    if let Some(r) = newest_run() {
        return Some(Copy::Run(r));
    }
    base().map(Copy::Base)
}

#[cfg(test)]
mod tests {
    use super::*;

    type C = Copy<u8, u8, u8, u8>;

    fn pick(tomb: bool, d: Option<u8>, f: Option<u8>, r: Option<u8>, b: Option<u8>) -> Option<C> {
        newest(|| tomb, || d, || f, || r, || b)
    }

    #[test]
    fn the_newest_layer_holding_the_id_wins() {
        assert_eq!(
            pick(false, Some(4), Some(3), Some(2), Some(1)),
            Some(Copy::Delta(4))
        );
        assert_eq!(
            pick(false, None, Some(3), Some(2), Some(1)),
            Some(Copy::Flushing(3))
        );
        assert_eq!(
            pick(false, None, None, Some(2), Some(1)),
            Some(Copy::Run(2))
        );
        assert_eq!(pick(false, None, None, None, Some(1)), Some(Copy::Base(1)));
    }

    #[test]
    fn a_tombstone_or_no_copy_is_no_current_copy() {
        assert_eq!(pick(true, None, None, Some(2), Some(1)), None);
        assert_eq!(pick(false, None, None, None, None), None);
    }

    #[test]
    fn layers_below_the_answer_are_not_asked() {
        let got: Option<C> = newest(
            || false,
            || Some(1),
            || panic!("flushing asked"),
            || panic!("runs asked"),
            || panic!("base asked"),
        );
        assert_eq!(got, Some(Copy::Delta(1)));
        let none: Option<C> = newest(
            || true,
            || panic!("delta asked"),
            || panic!("flushing asked"),
            || panic!("runs asked"),
            || panic!("base asked"),
        );
        assert_eq!(none, None);
    }
}
