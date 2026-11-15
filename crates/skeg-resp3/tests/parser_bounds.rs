// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The RESP parser's limits at their exact boundaries, through the public
//! entry the server decodes with: each guard admits its limit and refuses
//! one past it, refuses before it allocates, and reserves for the bytes that
//! arrived rather than for the count a header claims.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use skeg_resp3::{Frame, FrameDecoder, MAX_AGGREGATE_LEN, MAX_BULK_LEN, ParseError, parse_frame};

/// Counts the bytes this thread allocates; the test harness's other threads
/// do not move it.
struct Counting;

thread_local! {
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATED.try_with(|a| a.set(a.get() + layout.size()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATED.try_with(|a| a.set(a.get() + new_size.saturating_sub(layout.size())));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What `parse_frame(input)` answers and the bytes it allocated getting there.
fn parse_counted(input: &[u8]) -> (Result<Option<(Frame, usize)>, ParseError>, usize) {
    let before = ALLOCATED.with(Cell::get);
    let r = parse_frame(input);
    let after = ALLOCATED.with(Cell::get);
    (r, after - before)
}

const FRAME: usize = std::mem::size_of::<Frame>();

#[test]
fn a_length_is_admitted_at_its_limit_and_refused_past_it_before_any_allocation() {
    for marker in ['$', '!', '='] {
        let at = format!("{marker}{MAX_BULK_LEN}\r\n").into_bytes();
        let (r, allocated) = parse_counted(&at);
        assert_eq!(
            r,
            Ok(None),
            "{marker} at the limit is incomplete, not refused"
        );
        assert_eq!(
            allocated, 0,
            "{marker} at the limit allocated before its bytes arrived"
        );

        let past = format!("{marker}{}\r\n", MAX_BULK_LEN + 1).into_bytes();
        let (r, allocated) = parse_counted(&past);
        assert_eq!(
            r,
            Err(ParseError::BulkTooLarge(MAX_BULK_LEN + 1)),
            "{marker}"
        );
        assert_eq!(
            allocated, 0,
            "{marker} past the limit allocated before refusing"
        );
    }
}

#[test]
fn a_count_is_admitted_at_its_limit_and_refused_past_it_before_any_allocation() {
    for marker in ['*', '%', '~', '>'] {
        let at = format!("{marker}{MAX_AGGREGATE_LEN}\r\n").into_bytes();
        let (r, allocated) = parse_counted(&at);
        assert_eq!(
            r,
            Ok(None),
            "{marker} at the limit is incomplete, not refused"
        );
        assert_eq!(
            allocated, 0,
            "{marker} reserved for a claim with nothing behind it"
        );

        let past = format!("{marker}{}\r\n", MAX_AGGREGATE_LEN + 1).into_bytes();
        let (r, allocated) = parse_counted(&past);
        assert_eq!(
            r,
            Err(ParseError::AggregateTooLarge(MAX_AGGREGATE_LEN + 1)),
            "{marker}"
        );
        assert_eq!(
            allocated, 0,
            "{marker} past the limit allocated before refusing"
        );
    }
}

/// A map of N pairs is 2N frames: N frames are incomplete, 2N are the map.
#[test]
fn a_map_reads_two_frames_per_pair() {
    assert_eq!(parse_frame(b"%2\r\n:1\r\n:2\r\n:3\r\n"), Ok(None));
    let input = b"%2\r\n:1\r\n:2\r\n:3\r\n:4\r\n+next\r\n";
    let (frame, n) = parse_frame(input).unwrap().unwrap();
    assert_eq!(
        frame,
        Frame::Map(vec![
            (Frame::Integer(1), Frame::Integer(2)),
            (Frame::Integer(3), Frame::Integer(4))
        ])
    );
    assert_eq!(n, input.len() - b"+next\r\n".len());
}

/// The deepest frame admitted sits at depth 128; one more level is refused
/// with the depth it reached.
#[test]
fn nesting_is_admitted_at_its_limit_and_refused_one_level_past_it() {
    let nested = |levels: usize| {
        let mut v = b"*1\r\n".repeat(levels);
        v.extend_from_slice(b":1\r\n");
        v
    };
    let at = nested(128);
    let (_, n) = parse_frame(&at)
        .unwrap()
        .expect("128 levels is a complete frame");
    assert_eq!(n, at.len());
    assert_eq!(
        parse_frame(&nested(129)),
        Err(ParseError::NestingTooDeep(129))
    );
}

/// A claimed count reserves at most a slot per three bytes that arrived, and
/// never more than the speculative cap whatever arrived.
#[test]
fn an_aggregate_reserves_for_the_bytes_that_arrived_not_the_count_claimed() {
    // Four bytes behind a claim of a million: one slot.
    let (r, allocated) = parse_counted(b"*1048576\r\n:1\r\n");
    assert_eq!(r, Ok(None));
    assert!(
        allocated <= FRAME,
        "{allocated} bytes for one frame that arrived"
    );

    // Three levels of claims, each reserving for what is behind it.
    let input = b"*1048576\r\n*1048576\r\n*1048576\r\n:1\r\n";
    let (r, allocated) = parse_counted(input);
    assert_eq!(r, Ok(None));
    assert!(
        allocated <= 3 * (input.len() / 3) * FRAME,
        "{allocated} bytes for {} arrived",
        input.len()
    );

    // A thousand frames arrived behind the claim: the cap binds, not the input.
    let mut input = b"*1048576\r\n".to_vec();
    input.extend(b":1\r\n".repeat(1000));
    let (r, allocated) = parse_counted(&input);
    assert_eq!(r, Ok(None));
    assert!(
        allocated <= 1024 * FRAME,
        "{allocated} bytes: more than the speculative cap"
    );
}

/// A length-prefixed frame whose bytes are all there but whose trailing CRLF
/// is not is corrupt, not incomplete: waiting for more would let the stream
/// sit in the connection buffer and grow to its ceiling.
#[test]
fn a_length_prefixed_frame_with_a_wrong_terminator_is_refused_not_awaited() {
    for input in [&b"$3\r\nabcXY"[..], b"!3\r\nERRXY", b"=7\r\ntxt:abcXY"] {
        let r = parse_frame(input);
        assert!(
            matches!(r, Err(ParseError::Protocol(_))),
            "{:?}: {r:?}",
            String::from_utf8_lossy(input)
        );
        let mut d = FrameDecoder::new();
        d.feed(input);
        assert!(
            d.decode().is_err(),
            "{:?} decoded as waiting",
            String::from_utf8_lossy(input)
        );
    }
}
