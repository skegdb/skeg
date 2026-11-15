// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Stateful frame decoder over a streamed byte source.
//!
//! `parse_frame` is per-shot: it sees a `&[u8]` and reports complete /
//! incomplete / malformed. A real connection delivers bytes a chunk at a time
//! and may interleave multiple frames in one read. `FrameDecoder` wraps an
//! internal `BytesMut`: callers append received bytes via [`feed`] (or write
//! directly through [`buf_mut`] for `AsyncReadExt::read_buf`), then call
//! [`decode`] in a loop until it returns `Ok(None)`.
//!
//! Work is linear in the bytes fed, however they are split: a call resumes
//! where the last one stopped. The decoder keeps offsets into its buffer, not
//! frames: the elements of an incomplete aggregate are checked as they arrive,
//! without copying their payloads, and left in the buffer; the frame is built
//! when its last byte lands. Between reads a slow frame holds its bytes and,
//! while an aggregate is open, a stack of [`STACK_BYTES`].
//!
//! The memory charge for a read buffer is [`FrameDecoder::capacity`] times a
//! parse factor of two: the buffer and one copy the parser makes out of it.
//! The stack lives in that second share. It is allocated whole when an
//! aggregate opens and freed before the frame is built, so it never sits
//! beside the parse copy, and the share is never under half the floor charge
//! (4 KiB); `STACK_BYTES` is well under that.
//!
//! [`feed`]: FrameDecoder::feed
//! [`buf_mut`]: FrameDecoder::buf_mut
//! [`decode`]: FrameDecoder::decode

use bytes::BytesMut;

use crate::frame::Frame;
use crate::parser::{
    Header, MAX_NESTING_DEPTH, ParseError, aggregate_header, check_frame, find_crlf, is_marker,
    parse_frame,
};

/// Open aggregates the decoder can track: one per nesting level.
const STACK: usize = MAX_NESTING_DEPTH + 1;

/// What the stack of open aggregates costs while a frame is mid-flight.
pub const STACK_BYTES: usize = STACK * std::mem::size_of::<u32>();

/// Default initial capacity. One TCP read fits comfortably and a typical
/// short command fits without ever growing.
const DEFAULT_CAPACITY: usize = 4096;

#[derive(Debug)]
pub struct FrameDecoder {
    buf: BytesMut,
    /// Where the element being read starts. Everything before it belongs to
    /// the frame at the front of the buffer and has been checked.
    at: usize,
    /// How far past the element's marker the search for its first CRLF has
    /// gone without finding one.
    scanned: usize,
    /// The element's whole length, once its header says it.
    whole: Option<usize>,
    /// The frames still owed to each open aggregate, outermost first.
    /// Allocated at [`STACK`] when the first aggregate opens, never grown,
    /// and freed when the frame is done.
    owed: Vec<u32>,
    /// Test control: forget the progress at every call, as a per-shot parse
    /// of the buffer would.
    #[cfg(test)]
    restart: bool,
}

impl FrameDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: BytesMut::with_capacity(cap),
            at: 0,
            scanned: 0,
            whole: None,
            owed: Vec::new(),
            #[cfg(test)]
            restart: false,
        }
    }

    fn forget(&mut self) {
        self.at = 0;
        self.scanned = 0;
        self.whole = None;
        self.owed = Vec::new();
    }

    /// Bytes the stack of open aggregates holds: [`STACK_BYTES`] while one
    /// is open, nothing otherwise.
    #[must_use]
    pub fn stack_bytes(&self) -> usize {
        self.owed.capacity() * std::mem::size_of::<u32>()
    }

    /// Append `bytes` to the decoder's internal buffer.
    pub fn feed(&mut self, bytes: &[u8]) {
        #[cfg(any(test, feature = "work-count"))]
        let (cap, len) = (self.buf.capacity(), self.buf.len());
        self.buf.extend_from_slice(bytes);
        #[cfg(any(test, feature = "work-count"))]
        crate::work::add(bytes.len() + if self.buf.capacity() > cap { len } else { 0 });
    }

    /// Mutable handle on the internal buffer. Lets async I/O write into the
    /// decoder without an intermediate copy: e.g.
    /// `socket.read_buf(decoder.buf_mut()).await`. Appending keeps the
    /// decoder in step, and so does replacing an empty buffer; any other
    /// change to bytes already buffered is not seen.
    pub fn buf_mut(&mut self) -> &mut BytesMut {
        &mut self.buf
    }

    /// Bytes currently buffered (debug/metrics).
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.buf.len()
    }

    /// Bytes currently ALLOCATED, which is what the process pays for.
    ///
    /// `BytesMut` never gives capacity back on its own, so this and
    /// [`FrameDecoder::buffered`] can be far apart after a burst - and it is
    /// this one that a memory budget has to charge.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Try to decode one frame.
    ///
    /// # Returns
    /// - `Ok(Some(frame))`: a complete frame was decoded; its bytes have been
    ///   removed from the buffer.
    /// - `Ok(None)`: the buffer holds an incomplete frame; feed more bytes.
    /// - `Err(...)`: the buffered bytes do not form a valid RESP frame.
    ///
    /// # Errors
    ///
    /// Surfaces any `ParseError` raised by [`crate::parse_frame`]. The bad
    /// bytes remain in the buffer: callers that want to recover should
    /// discard the decoder and close the connection (RESP has no resync
    /// marker, so a malformed prefix is generally fatal).
    pub fn decode(&mut self) -> Result<Option<Frame>, ParseError> {
        #[cfg(test)]
        if self.restart {
            self.forget();
        }
        if self.at > self.buf.len() {
            // The buffer was replaced under the decoder.
            self.forget();
        }
        loop {
            let Some(len) = self.element()? else {
                return Ok(None);
            };
            // One element done: it pays one frame to the innermost open
            // aggregate, and an aggregate paid in full pays its parent.
            self.at += len;
            loop {
                match self.owed.last_mut() {
                    None => return self.take_front(),
                    Some(0) => {
                        self.owed.pop();
                    }
                    Some(n) => {
                        *n -= 1;
                        if *n > 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    /// The length of the next element that is not an open aggregate (a
    /// scalar, a null or empty aggregate) once it is complete, opening the
    /// aggregate headers before it on the way; `None` while bytes are missing.
    fn element(&mut self) -> Result<Option<usize>, ParseError> {
        loop {
            let rest = &self.buf[self.at..];
            if let Some(whole) = self.whole {
                if rest.len() < whole {
                    return Ok(None);
                }
                return self.scalar();
            }
            if rest.is_empty() {
                return Ok(None);
            }
            let depth = self.owed.len();
            if depth > MAX_NESTING_DEPTH {
                return Err(ParseError::NestingTooDeep(depth));
            }
            if !is_marker(rest[0]) {
                return Err(ParseError::UnknownTypeMarker(rest[0]));
            }
            // A CRLF split across feeds: its CR is the last byte searched.
            let from = 1 + self.scanned.saturating_sub(1);
            let Some(cr) = find_crlf(&rest[from..]).map(|i| from + i) else {
                self.scanned = rest.len() - 1;
                return Ok(None);
            };
            self.scanned = 0;
            match aggregate_header(rest[0], &rest[1..cr]) {
                // A scalar is read whole, or refused, on its first line; only
                // a length-prefixed one can still be waiting for its payload,
                // and its header, read without error, says how long it is.
                None => {
                    if let Some((_, n)) = check_frame(rest, depth)? {
                        return Ok(Some(n));
                    } else {
                        let payload = std::str::from_utf8(&rest[1..cr])
                            .ok()
                            .and_then(|l| l.parse::<usize>().ok());
                        let payload = payload.ok_or(ParseError::Protocol(
                            "frame length out of step with its header",
                        ))?;
                        self.whole = Some(cr + 2 + payload + 2);
                    }
                }
                Some(header) => match header? {
                    Header::Null | Header::Frames(0) => return Ok(Some(cr + 2)),
                    Header::Frames(n) => {
                        self.at += cr + 2;
                        if self.owed.capacity() == 0 {
                            self.owed = Vec::with_capacity(STACK);
                        }
                        // At most 2 * MAX_AGGREGATE_LEN, and depth was checked
                        // against MAX_NESTING_DEPTH: no growth, no truncation.
                        self.owed
                            .push(u32::try_from(n).expect("an aggregate's frames fit in u32"));
                    }
                },
            }
        }
    }

    /// The scalar at `at`, whole in the buffer: checked, its length returned.
    fn scalar(&mut self) -> Result<Option<usize>, ParseError> {
        let whole = self.whole.take().expect("a scalar's length is known");
        match check_frame(&self.buf[self.at..self.at + whole], self.owed.len())? {
            Some((_, n)) if n == whole => Ok(Some(n)),
            _ => Err(ParseError::Protocol(
                "frame length out of step with its header",
            )),
        }
    }

    /// The frame at the front of the buffer, whole: the stack freed, then
    /// the frame built and its bytes removed.
    fn take_front(&mut self) -> Result<Option<Frame>, ParseError> {
        let end = self.at;
        self.forget();
        match parse_frame(&self.buf[..end])? {
            Some((frame, n)) if n == end => {
                let _ = self.buf.split_to(n);
                Ok(Some(frame))
            }
            _ => Err(ParseError::Protocol(
                "frame length out of step with its header",
            )),
        }
    }
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::encode_frame;
    use crate::version::ProtoVersion;
    use bytes::Bytes;

    /// Units of work allowed per input byte and per frame. Generous: the
    /// contract is that work grows with the input, not that it is small.
    const PER_UNIT: u64 = 16;

    /// `input` fed in pieces of `piece` bytes, decoding after each: the
    /// frames out and the work it took.
    fn fed_in_pieces(input: &[u8], piece: usize) -> (Vec<Frame>, u64) {
        fed_in_pieces_by(FrameDecoder::with_capacity(16), input, piece)
    }

    fn fed_in_pieces_by(mut d: FrameDecoder, input: &[u8], piece: usize) -> (Vec<Frame>, u64) {
        let _ = crate::work::take();
        let mut out = Vec::new();
        for chunk in input.chunks(piece) {
            d.feed(chunk);
            while let Some(f) = d.decode().unwrap() {
                out.push(f);
            }
        }
        assert_eq!(d.buffered(), 0, "bytes left undecoded");
        (out, crate::work::take())
    }

    fn assert_linear(what: &str, input: &[u8], frames: usize, work: u64) {
        let bound = PER_UNIT * (input.len() + frames) as u64;
        assert!(
            work <= bound,
            "{what}: work {work} for {} bytes and {frames} frames, bound {bound}",
            input.len()
        );
    }

    /// A line whose CRLF arrives last, fed a byte at a time.
    #[test]
    fn a_long_line_fed_byte_by_byte_costs_linear_work() {
        let mut input = b"+".to_vec();
        input.extend(std::iter::repeat_n(b'a', 8192));
        input.extend_from_slice(b"\r\n");
        let (frames, work) = fed_in_pieces(&input, 1);
        assert_eq!(frames.len(), 1);
        assert_linear("long line", &input, 1, work);
    }

    /// An aggregate whose children arrive one feed each: the complete ones
    /// must not be parsed again at every feed.
    #[test]
    fn an_aggregate_whose_children_arrive_one_at_a_time_costs_linear_work() {
        const K: usize = 512;
        let child = b"$3\r\nabc\r\n";
        let mut input = format!("*{K}\r\n").into_bytes();
        for _ in 0..K {
            input.extend_from_slice(child);
        }
        let (frames, work) = fed_in_pieces(&input, child.len());
        assert!(matches!(&frames[..], [Frame::Array(items)] if items.len() == K));
        assert_linear("children one at a time", &input, K + 1, work);
    }

    /// Nested aggregates, fed a byte at a time.
    #[test]
    fn nested_aggregates_fed_byte_by_byte_cost_linear_work() {
        const DEPTH: usize = 32;
        let mut input = b"*1\r\n".repeat(DEPTH);
        input.extend_from_slice(b":1\r\n");
        let (frames, work) = fed_in_pieces(&input, 1);
        assert_eq!(frames.len(), 1);
        assert_linear("nesting", &input, DEPTH + 1, work);
    }

    /// Valid frames of every kind, fed a byte at a time: the same frames as
    /// one feed, at linear work.
    #[test]
    fn valid_frames_split_at_every_byte_decode_the_same_at_linear_work() {
        let corpus: &[&[u8]] = &[
            b"*3\r\n$5\r\nHELLO\r\n$1\r\n3\r\n$4\r\nAUTH\r\n",
            b"%2\r\n+a\r\n:1\r\n+b\r\n#t\r\n",
            b"~2\r\n,1.5\r\n(12345678901234567890\r\n",
            b">2\r\n=8\r\ntxt:abcd\r\n!5\r\nERR x\r\n",
            b"*2\r\n_\r\n*1\r\n$0\r\n\r\n",
        ];
        for input in corpus {
            let (whole, _) = fed_in_pieces(input, input.len());
            let (bytewise, work) = fed_in_pieces(input, 1);
            assert_eq!(bytewise, whole, "{:?}", String::from_utf8_lossy(input));
            assert_linear(&String::from_utf8_lossy(input), input, 8, work);
        }
    }

    /// A decoder that forgets its progress at every call, as the per-shot
    /// parse it replaces did.
    fn restarting() -> FrameDecoder {
        let mut d = FrameDecoder::with_capacity(16);
        d.restart = true;
        d
    }

    /// The families above at size `n`: the input and how it is fed.
    fn family(which: &str, n: usize) -> (Vec<u8>, usize) {
        match which {
            "long line" => {
                let mut v = b"+".to_vec();
                v.extend(std::iter::repeat_n(b'a', n));
                v.extend_from_slice(b"\r\n");
                (v, 1)
            }
            "children" => {
                let mut v = format!("*{n}\r\n").into_bytes();
                for _ in 0..n {
                    v.extend_from_slice(b"$3\r\nabc\r\n");
                }
                (v, 9)
            }
            "nesting" => {
                let mut v = b"*1\r\n".repeat(n);
                v.extend_from_slice(b":1\r\n");
                (v, 1)
            }
            "long bulk header" => {
                let mut v = b"$".to_vec();
                v.extend(std::iter::repeat_n(b'0', n));
                v.extend_from_slice(b"5\r\nhello\r\n");
                (v, 1)
            }
            "long header and payload" => {
                let mut v = b"$".to_vec();
                v.extend(std::iter::repeat_n(b'0', n));
                v.extend_from_slice(format!("{n}\r\n").as_bytes());
                v.extend(std::iter::repeat_n(b'b', n));
                v.extend_from_slice(b"\r\n");
                (v, 1)
            }
            "long bulk" => {
                let mut v = format!("${n}\r\n").into_bytes();
                v.extend(std::iter::repeat_n(b'b', n));
                v.extend_from_slice(b"\r\n");
                (v, 1)
            }
            _ => unreachable!(),
        }
    }

    const FAMILIES: [(&str, usize); 6] = [
        ("long line", 1024),
        ("children", 128),
        ("nesting", 16),
        ("long bulk header", 1024),
        ("long header and payload", 1024),
        ("long bulk", 1024),
    ];

    /// Work per family at sizes n, 2n, 4n, 8n: within the linear bound at
    /// each, and growing about as the input does.
    #[test]
    fn work_grows_with_the_input_in_every_family() {
        for (which, n) in FAMILIES {
            let mut per_byte = Vec::new();
            for k in [1, 2, 4, 8] {
                let (input, piece) = family(which, n * k);
                let (frames, work) = fed_in_pieces(&input, piece);
                assert_eq!(frames.len(), 1, "{which} at {}", n * k);
                assert_linear(which, &input, 1 + n * k, work);
                per_byte.push(work as f64 / input.len() as f64);
                eprintln!(
                    "work {which} size {} bytes {} work {work}",
                    n * k,
                    input.len()
                );
            }
            assert!(
                per_byte[3] <= per_byte[0] * 1.5 + 1.0,
                "{which}: work per byte {per_byte:?}"
            );
        }
    }

    /// Negative control: the same families, rescanned from the front at every
    /// call, break the bound the tests above hold. The counters see a rescan.
    #[test]
    fn a_decoder_that_rescans_from_the_front_breaks_the_bound() {
        for (which, n) in FAMILIES {
            if which == "long bulk" {
                // A payload is waited for by length, not scanned: no rescan to see.
                continue;
            }
            let (input, piece) = family(which, n * 8);
            let (frames, work) = fed_in_pieces_by(restarting(), &input, piece);
            assert_eq!(frames.len(), 1, "{which}");
            let bound = PER_UNIT * (input.len() + 1 + n * 8) as u64;
            eprintln!(
                "rescan {which} bytes {} work {work} bound {bound}",
                input.len()
            );
            assert!(
                work > bound,
                "{which}: a rescan cost {work}, within {bound}"
            );
        }
    }

    /// What a per-shot parse of the whole input says: the frames, the error
    /// that stops it if any, and the bytes left.
    #[derive(Debug, PartialEq)]
    struct Outcome {
        frames: Vec<Frame>,
        error: Option<ParseError>,
        left: usize,
    }

    fn per_shot(input: &[u8]) -> Outcome {
        let (mut frames, mut at) = (Vec::new(), 0);
        loop {
            match parse_frame(&input[at..]) {
                Ok(Some((f, n))) => {
                    frames.push(f);
                    at += n;
                }
                Ok(None) => {
                    return Outcome {
                        frames,
                        error: None,
                        left: input.len() - at,
                    };
                }
                Err(e) => {
                    return Outcome {
                        frames,
                        error: Some(e),
                        left: input.len() - at,
                    };
                }
            }
        }
    }

    /// `input` fed in the pieces `cuts` ends, decoding after each feed.
    fn fed_at(input: &[u8], cuts: &[usize]) -> Outcome {
        let mut d = FrameDecoder::with_capacity(16);
        let mut frames = Vec::new();
        let mut from = 0;
        for &to in cuts.iter().chain(std::iter::once(&input.len())) {
            d.feed(&input[from..to]);
            from = to;
            loop {
                match d.decode() {
                    Ok(Some(f)) => frames.push(f),
                    Ok(None) => break,
                    Err(e) => {
                        return Outcome {
                            frames,
                            error: Some(e),
                            left: d.buffered() + input.len() - from,
                        };
                    }
                }
            }
        }
        Outcome {
            frames,
            error: None,
            left: d.buffered(),
        }
    }

    fn corpus() -> Vec<Vec<u8>> {
        let mut c: Vec<Vec<u8>> = [
            &b"+OK\r\n:42\r\n$3\r\nabc\r\n"[..],
            b"*2\r\n:1\r\n$5\r\nhe",
            b"+a\rb\r\n+a\nb\r\n",
            b"*2\r\n*1\r\n:1\r\nX",
            b"%1\r\n+k\r\n*1\r\n:x\r\n",
            b"*1048577\r\n",
            b"$67108865\r\n",
            b"=3\r\nabc\r\n",
            b"$5\r\nhelloXY",
            b"%-1\r\n*-1\r\n*0\r\n%0\r\n",
            b"_x\r\n",
            b"*3\r\n$-1\r\n=8\r\ntxt:abcd\r\n!5\r\nERR x\r\n",
            b">1\r\n~1\r\n#t\r\n,1.5\r\n(1\r\n",
            b"*1\r\n#x\r\n",
        ]
        .iter()
        .map(|b| b.to_vec())
        .collect();
        let mut deep = b"*1\r\n".repeat(crate::parser::MAX_NESTING_DEPTH + 2);
        deep.extend_from_slice(b":1\r\n");
        c.push(deep);
        c
    }

    /// Split inputs decode as one per-shot parse of the whole: the same
    /// frames, the same error, the same bytes left. Every split of an input
    /// of up to 13 bytes; every two-piece split of the others, and a sample
    /// of three-piece ones, whose second cut is at most 24 bytes past the first.
    #[test]
    fn any_split_decodes_as_one_parse_of_the_whole() {
        for input in corpus() {
            let want = per_shot(&input);
            let n = input.len();
            let show = String::from_utf8_lossy(&input).into_owned();
            if n <= 13 {
                for mask in 0u32..(1 << (n - 1)) {
                    let cuts: Vec<usize> = (1..n).filter(|i| mask & (1 << (i - 1)) != 0).collect();
                    assert_eq!(fed_at(&input, &cuts), want, "{show:?} cut at {cuts:?}");
                }
            }
            for a in 0..=n {
                assert_eq!(fed_at(&input, &[a]), want, "{show:?} cut at {a}");
                for b in a..=n.min(a + 24) {
                    assert_eq!(fed_at(&input, &[a, b]), want, "{show:?} cut at {a}, {b}");
                }
            }
        }
    }

    /// A CRLF whose CR ends one feed and whose LF starts the next ends the
    /// line there, and a lone CR does not.
    #[test]
    fn a_crlf_split_across_feeds_ends_the_line() {
        let mut d = FrameDecoder::new();
        d.feed(b"+ab\r");
        assert_eq!(d.decode().unwrap(), None);
        d.feed(b"\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("ab".into())));
        d.feed(b"+a\r");
        assert_eq!(d.decode().unwrap(), None);
        d.feed(b"b\r");
        assert_eq!(d.decode().unwrap(), None);
        d.feed(b"\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("a\rb".into())));
    }

    /// Replacing an empty buffer, as the server does when it trims an idle
    /// one, leaves the decoder in step.
    #[test]
    fn an_empty_buffer_replaced_leaves_the_decoder_in_step() {
        let mut d = FrameDecoder::new();
        d.feed(b"*2\r\n:1\r\n");
        assert_eq!(d.decode().unwrap(), None);
        d.feed(b":2\r\n");
        assert!(d.decode().unwrap().is_some());
        *d.buf_mut() = BytesMut::with_capacity(4096);
        d.feed(b"+OK\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
    }

    /// The stack of open aggregates is allocated whole when the first one
    /// opens, never grows to the deepest nesting allowed, and is freed when
    /// the frame is done, when an incomplete one is forgotten and on drop.
    /// A frame with no aggregate never has one.
    #[test]
    fn the_stack_is_held_only_while_an_aggregate_is_open() {
        let mut d = FrameDecoder::new();
        assert_eq!(d.stack_bytes(), 0);
        d.feed(b"$5\r\nhe");
        assert_eq!(d.decode().unwrap(), None);
        assert_eq!(d.stack_bytes(), 0, "a bulk opens no aggregate");
        d.feed(b"llo\r\n");
        assert!(d.decode().unwrap().is_some());

        let depth = crate::parser::MAX_NESTING_DEPTH;
        d.feed(&b"*1\r\n".repeat(depth));
        assert_eq!(d.decode().unwrap(), None);
        assert_eq!(d.stack_bytes(), STACK_BYTES, "open at depth {depth}");
        d.feed(b"*1\r\n");
        assert_eq!(d.decode().unwrap(), None);
        assert_eq!(
            (d.owed.len(), d.stack_bytes()),
            (STACK, STACK_BYTES),
            "the deepest nesting, no growth"
        );
        d.feed(b":1\r\n");
        assert_eq!(d.decode(), Err(ParseError::NestingTooDeep(STACK)));
        drop(d);

        let mut d = FrameDecoder::new();
        d.feed(&b"*1\r\n".repeat(depth));
        d.feed(b":1\r\n");
        assert!(d.decode().unwrap().is_some());
        assert_eq!(d.stack_bytes(), 0, "freed once the frame is done");
        assert_eq!(d.decode().unwrap(), None);
        assert_eq!(d.stack_bytes(), 0, "an idle decoder holds none");

        let mut d = FrameDecoder::new();
        d.feed(b"*2\r\n:1\r\n");
        assert_eq!(d.decode().unwrap(), None);
        assert_eq!(d.stack_bytes(), STACK_BYTES);
        d.buf_mut().clear();
        *d.buf_mut() = BytesMut::with_capacity(4096);
        d.feed(b"+OK\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
        assert_eq!(
            d.stack_bytes(),
            0,
            "freed when an incomplete frame is forgotten"
        );
    }

    /// Checking an element copies none of its payload, and says what
    /// parsing it says: the same length, the same error, the same wait.
    #[test]
    fn checking_an_element_copies_nothing_and_agrees_with_parsing_it() {
        use crate::parser::check_frame;
        let empty = |f: &Frame| match f {
            Frame::Simple(s) | Frame::Error(s) | Frame::BigNumber(s) => {
                s.is_empty() && s.capacity() == 0
            }
            Frame::Bulk(b) | Frame::Verbatim { data: b, .. } => b.is_empty(),
            Frame::BlobError { code, message } => code.capacity() == 0 && message.capacity() == 0,
            _ => true,
        };
        let scalars: &[&[u8]] = &[
            b"+hello\r\n",
            b"-ERR x\r\n",
            b":7\r\n",
            b"$5\r\nhello\r\n",
            b"$-1\r\n",
            b"_\r\n",
            b"#t\r\n",
            b",1.5\r\n",
            b"!5\r\nERR x\r\n",
            b"=8\r\ntxt:abcd\r\n",
            b"(123\r\n",
            b"$5\r\nhel",
            b"+hel",
            b"$5\r\nhelloXY",
            b"=3\r\nabc\r\n",
            b"(1x\r\n",
            b"#x\r\n",
            b"_x\r\n",
            b"$67108865\r\n",
            b"+\xff\r\n",
        ];
        for input in scalars {
            let show = String::from_utf8_lossy(input);
            let (checked, parsed) = (check_frame(input, 0), parse_frame(input));
            match (&checked, &parsed) {
                (Ok(Some((f, n))), Ok(Some((_, m)))) => {
                    assert_eq!(n, m, "{show:?}");
                    assert!(empty(f), "{show:?}: the check copied {f:?}");
                }
                _ => assert_eq!(checked, parsed, "{show:?}"),
            }
        }
    }

    #[test]
    fn empty_decoder_returns_none() {
        let mut d = FrameDecoder::new();
        assert!(d.decode().unwrap().is_none());
        assert_eq!(d.buffered(), 0);
    }

    #[test]
    fn one_complete_frame_in_one_feed() {
        let mut d = FrameDecoder::new();
        d.feed(b"+OK\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
        assert_eq!(d.buffered(), 0);
        assert!(d.decode().unwrap().is_none());
    }

    #[test]
    fn partial_then_complete() {
        let mut d = FrameDecoder::new();
        d.feed(b"+O");
        assert!(d.decode().unwrap().is_none());
        d.feed(b"K\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
    }

    #[test]
    fn two_frames_in_one_feed_decode_in_order() {
        let mut d = FrameDecoder::new();
        d.feed(b"+OK\r\n:42\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
        assert_eq!(d.decode().unwrap(), Some(Frame::Integer(42)));
        assert!(d.decode().unwrap().is_none());
    }

    #[test]
    fn second_frame_partially_buffered() {
        let mut d = FrameDecoder::new();
        d.feed(b"+OK\r\n:4");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("OK".into())));
        // Second frame is incomplete.
        assert!(d.decode().unwrap().is_none());
        d.feed(b"2\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Integer(42)));
    }

    #[test]
    fn malformed_marker_propagates_error() {
        let mut d = FrameDecoder::new();
        d.feed(b"X\r\n");
        let err = d.decode().unwrap_err();
        assert!(matches!(err, ParseError::UnknownTypeMarker(b'X')));
    }

    #[test]
    fn buf_mut_extends_internal_buffer() {
        // Simulates the AsyncReadExt::read_buf integration: the I/O layer
        // writes into our buffer; we then decode.
        let mut d = FrameDecoder::new();
        d.buf_mut().extend_from_slice(b"+ack\r\n");
        assert_eq!(d.decode().unwrap(), Some(Frame::Simple("ack".into())));
    }

    /// Feed `bytes` to the decoder one byte at a time. Each step calls
    /// `decode` and asserts the frame appears at the exact step where the
    /// final byte lands. This is the boundary-fuzz that proves the state is
    /// preserved across arbitrarily small chunks.
    fn one_byte_at_a_time(bytes: &[u8], expected: &Frame) {
        let mut d = FrameDecoder::new();
        let last = bytes.len() - 1;
        for (i, &b) in bytes.iter().enumerate() {
            d.feed(&[b]);
            let got = d.decode().unwrap();
            if i == last {
                assert_eq!(
                    got.as_ref(),
                    Some(expected),
                    "frame should emerge on the final byte; bytes={bytes:?}"
                );
            } else {
                assert!(
                    got.is_none(),
                    "frame appeared too early at byte {i} of {}",
                    bytes.len()
                );
            }
        }
    }

    #[test]
    fn boundary_fuzz_simple_string() {
        one_byte_at_a_time(b"+OK\r\n", &Frame::Simple("OK".into()));
    }

    #[test]
    fn boundary_fuzz_bulk() {
        one_byte_at_a_time(
            b"$5\r\nhello\r\n",
            &Frame::Bulk(Bytes::from_static(b"hello")),
        );
    }

    #[test]
    fn boundary_fuzz_array_of_bulks() {
        one_byte_at_a_time(
            b"*2\r\n$3\r\nGET\r\n$3\r\nfoo\r\n",
            &Frame::Array(vec![
                Frame::Bulk(Bytes::from_static(b"GET")),
                Frame::Bulk(Bytes::from_static(b"foo")),
            ]),
        );
    }

    #[test]
    fn boundary_fuzz_resp3_map_with_double() {
        // Simulates a VSEARCH-style response: map { score => Double }.
        one_byte_at_a_time(
            b"%1\r\n+score\r\n,0.95\r\n",
            &Frame::Map(vec![(Frame::Simple("score".into()), Frame::Double(0.95))]),
        );
    }

    /// Round-trip: encode each Frame, feed the encoded bytes split at every
    /// possible position, decode, assert equality. Exhaustive boundary check
    /// across the full surface of RESP3 types.
    #[test]
    fn encode_then_decode_at_every_split() {
        let cases = vec![
            Frame::Simple("OK".into()),
            Frame::Integer(0),
            Frame::Integer(-9999),
            Frame::Bulk(Bytes::from_static(b"hello world")),
            Frame::Null,
            Frame::Array(vec![Frame::Integer(1), Frame::Simple("ok".into())]),
            Frame::Boolean(true),
            Frame::Double(2.5),
            Frame::Map(vec![(Frame::Simple("k".into()), Frame::Integer(1))]),
            Frame::Set(vec![Frame::Simple("a".into())]),
        ];
        for frame in cases {
            let mut encoded = BytesMut::new();
            encode_frame(&frame, ProtoVersion::Resp3, &mut encoded);
            let total = encoded.len();
            for split in 0..=total {
                let mut d = FrameDecoder::new();
                d.feed(&encoded[..split]);
                let first = d.decode().unwrap();
                if split < total {
                    assert!(
                        first.is_none(),
                        "frame emerged early at split {split}/{total} for {frame:?}"
                    );
                }
                d.feed(&encoded[split..]);
                let second = d.decode().unwrap();
                let decoded = first.or(second);
                assert_eq!(
                    decoded.as_ref(),
                    Some(&frame),
                    "split {split}/{total} failed for {frame:?}"
                );
            }
        }
    }

    #[test]
    fn back_to_back_frames_via_byte_stream() {
        let mut a = BytesMut::new();
        encode_frame(&Frame::Simple("first".into()), ProtoVersion::Resp3, &mut a);
        encode_frame(&Frame::Integer(7), ProtoVersion::Resp3, &mut a);
        encode_frame(
            &Frame::Bulk(Bytes::from_static(b"third")),
            ProtoVersion::Resp3,
            &mut a,
        );

        let mut d = FrameDecoder::new();
        // Feed in arbitrary 3-byte chunks, draining decode after each feed.
        let mut decoded: Vec<Frame> = Vec::new();
        for chunk in a.chunks(3) {
            d.feed(chunk);
            while let Some(f) = d.decode().unwrap() {
                decoded.push(f);
            }
        }
        assert_eq!(
            decoded,
            vec![
                Frame::Simple("first".into()),
                Frame::Integer(7),
                Frame::Bulk(Bytes::from_static(b"third")),
            ]
        );
        assert_eq!(d.buffered(), 0);
    }
}
