// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Streaming-friendly RESP parser.
//!
//! `parse_frame` returns `Ok(Some((frame, n)))` when a full frame has been
//! decoded from the front of `input` (n is the number of bytes consumed),
//! `Ok(None)` if more bytes are needed, and `Err(...)` on malformed input.
//!
//! Covers RESP2 (`+`, `-`, `:`, `$`, `*`) and RESP3 (`_`, `#`, `,`, `%`, `~`,
//! `>`, `!`, `=`, `(`). Streaming aggregates (`*?`, `%?`) are not implemented:
//! skeg does not produce them and the spec allows servers to ignore them.

use bytes::Bytes;

use crate::frame::Frame;

/// Max child count for an aggregate (array/map/set/push). Caps the worst-case
/// pre-allocation a malicious client can force. Redis uses similar limits.
pub const MAX_AGGREGATE_LEN: usize = 1_048_576;
/// Max bulk/verbatim payload size. A single RESP3 connection can pin this
/// many bytes in the decoder buffer before the memory governor is ever
/// consulted (CWE-400), so it is capped to the largest frame skeg has any
/// legitimate reason to accept rather than mirroring Redis's 512 MiB
/// `proto-max-bulk-len` default. No documented or tested code path (KV value,
/// vector, or SKEG.VMSET batch) needs more than 64 MiB in a single frame.
pub const MAX_BULK_LEN: usize = 64 * 1024 * 1024;
/// Max aggregate nesting depth. Bounds the recursive descent so a stream of
/// nested aggregate headers (e.g. `*1\r\n` repeated) cannot overflow the stack
/// and abort the process. Redis uses 128.
pub const MAX_NESTING_DEPTH: usize = 128;
/// Cap on the *speculative* pre-allocation for an aggregate. The declared count
/// is checked against `MAX_AGGREGATE_LEN` but that still permits ~1M-element
/// reservations, and one per nesting level held live at once - `GiBs` of heap
/// from a few bytes of headers. Reserve at most this, then grow as real
/// elements arrive (bounded anyway by the bytes actually sent).
const PREALLOC_CAP: usize = 1024;

/// The smallest a RESP frame can be: a type marker and a CRLF, as in `_\r\n`.
/// Nothing declared can arrive in fewer bytes than this each, so the input
/// still buffered is itself a bound on how many elements are really there.
const MIN_FRAME_BYTES: usize = 3;

/// How many slots to reserve for an aggregate of `frame_count` elements whose
/// remaining input is `body_len` bytes.
///
/// The declared count is checked against [`MAX_AGGREGATE_LEN`], but a header
/// is eight bytes and the count it declares is a CLAIM. Reserving for the
/// claim let `*1048576\r\n` buy a million slots, one per nesting level held
/// live at once, rebuilt on every read of a connection that never completes
/// the frame - megabytes of heap from a few hundred bytes of input, and
/// invisible to the connection buffer's own ceiling because none of it is in
/// the buffer.
///
/// So the bytes that actually arrived get a vote, and they are the binding
/// one: a claim can be any size, `body_len` cannot.
fn prealloc(frame_count: usize, body_len: usize) -> usize {
    frame_count
        .min(PREALLOC_CAP)
        .min(body_len / MIN_FRAME_BYTES)
}

pub type ParseResult = Result<Option<(Frame, usize)>, ParseError>;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ParseError {
    #[error("unknown type marker: 0x{0:02X}")]
    UnknownTypeMarker(u8),
    #[error("invalid utf-8 in line")]
    InvalidUtf8,
    #[error("invalid integer: {0}")]
    InvalidInteger(String),
    #[error("invalid length: {0}")]
    InvalidLength(i64),
    #[error("aggregate too large: {0}")]
    AggregateTooLarge(usize),
    #[error("aggregate nesting too deep: {0}")]
    NestingTooDeep(usize),
    #[error("bulk too large: {0}")]
    BulkTooLarge(usize),
    #[error("protocol violation: {0}")]
    Protocol(&'static str),
    #[error("invalid boolean payload: {0:?}")]
    InvalidBoolean(Vec<u8>),
    #[error("invalid double: {0}")]
    InvalidDouble(String),
    #[error("invalid verbatim string: missing 3-char fmt + ':' prefix")]
    InvalidVerbatim,
    #[error("unexpected payload between type marker and CRLF")]
    UnexpectedPayload,
}

/// Parse one frame from the front of `input`.
///
/// # Errors
///
/// Returns `ParseError::UnknownTypeMarker` if the first byte is not a
/// recognised RESP marker, and the various specific variants when a length
/// prefix, integer, or aggregate exceeds limits or fails to parse.
pub fn parse_frame(input: &[u8]) -> ParseResult {
    parse_frame_depth::<true>(input, 0)
}

/// [`parse_frame`] at nesting `depth` without building the frame: the same
/// checks and the same length, and a placeholder that copies nothing in the
/// frame's place. The incremental decoder checks elements with it as they
/// arrive.
pub(crate) fn check_frame(input: &[u8], depth: usize) -> ParseResult {
    parse_frame_depth::<false>(input, depth)
}

/// Inner parser that tracks aggregate nesting `depth`. Each level of array/map/
/// set/push recurses with `depth + 1`; exceeding [`MAX_NESTING_DEPTH`] is a
/// `NestingTooDeep` error rather than unbounded recursion (stack-overflow `DoS`).
/// `B` builds the frame; without it the payloads are checked, not copied.
fn parse_frame_depth<const B: bool>(input: &[u8], depth: usize) -> ParseResult {
    #[cfg(any(test, feature = "work-count"))]
    crate::work::add(1);
    if input.is_empty() {
        return Ok(None);
    }
    if depth > MAX_NESTING_DEPTH {
        return Err(ParseError::NestingTooDeep(depth));
    }
    let body = &input[1..];
    match input[0] {
        // RESP2
        b'+' => Ok(parse_line::<B>(body)?.map(|(s, n)| (Frame::Simple(s), n + 1))),
        b'-' => Ok(parse_line::<B>(body)?.map(|(s, n)| (Frame::Error(s), n + 1))),
        b':' => Ok(parse_integer_line(body)?.map(|(i, n)| (Frame::Integer(i), n + 1))),
        b'$' => Ok(shift(parse_bulk::<B>(body)?)),
        b'*' => Ok(shift(parse_aggregate::<B>(body, AggKind::Array, depth)?)),
        // RESP3
        b'_' => Ok(shift(parse_null_resp3(body)?)),
        b'#' => Ok(shift(parse_boolean(body)?)),
        b',' => Ok(shift(parse_double(body)?)),
        b'%' => Ok(shift(parse_aggregate::<B>(body, AggKind::Map, depth)?)),
        b'~' => Ok(shift(parse_aggregate::<B>(body, AggKind::Set, depth)?)),
        b'>' => Ok(shift(parse_aggregate::<B>(body, AggKind::Push, depth)?)),
        b'!' => Ok(shift(parse_blob_error::<B>(body)?)),
        b'=' => Ok(shift(parse_verbatim::<B>(body)?)),
        b'(' => Ok(shift(parse_big_number::<B>(body)?)),
        c => Err(ParseError::UnknownTypeMarker(c)),
    }
}

/// Advance the consumed-bytes counter by 1 to account for the type marker
/// stripped before dispatch.
fn shift(opt: Option<(Frame, usize)>) -> Option<(Frame, usize)> {
    opt.map(|(f, n)| (f, n + 1))
}

pub(crate) fn find_crlf(input: &[u8]) -> Option<usize> {
    let found = input.windows(2).position(|w| w == b"\r\n");
    #[cfg(any(test, feature = "work-count"))]
    crate::work::add(found.map_or(input.len(), |at| at + 2));
    found
}

/// Parse `<line>\r\n`. Returns the line text (without CRLF) and the total
/// number of bytes consumed (line length + 2).
fn parse_line<const B: bool>(body: &[u8]) -> Result<Option<(String, usize)>, ParseError> {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    let line = std::str::from_utf8(&body[..end]).map_err(|_| ParseError::InvalidUtf8)?;
    Ok(Some((owned::<B>(line), end + 2)))
}

/// `s` copied when building, an empty string (no allocation) otherwise.
fn owned<const B: bool>(s: &str) -> String {
    if B { s.to_string() } else { String::new() }
}

/// `b` copied when building, empty bytes (no allocation) otherwise.
fn copied<const B: bool>(b: &[u8]) -> Bytes {
    if B {
        Bytes::copy_from_slice(b)
    } else {
        Bytes::new()
    }
}

fn parse_integer_line(body: &[u8]) -> Result<Option<(i64, usize)>, ParseError> {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    let s = std::str::from_utf8(&body[..end]).map_err(|_| ParseError::InvalidUtf8)?;
    let n: i64 = s
        .parse()
        .map_err(|_| ParseError::InvalidInteger(s.to_string()))?;
    Ok(Some((n, end + 2)))
}

fn parse_bulk<const B: bool>(body: &[u8]) -> ParseResult {
    let Some(len_end) = find_crlf(body) else {
        return Ok(None);
    };
    let len_str = std::str::from_utf8(&body[..len_end]).map_err(|_| ParseError::InvalidUtf8)?;
    let len: i64 = len_str
        .parse()
        .map_err(|_| ParseError::InvalidInteger(len_str.to_string()))?;
    if len == -1 {
        // RESP2 null bulk.
        return Ok(Some((Frame::Null, len_end + 2)));
    }
    let Ok(len) = usize::try_from(len) else {
        return Err(ParseError::InvalidLength(len));
    };
    if len > MAX_BULK_LEN {
        return Err(ParseError::BulkTooLarge(len));
    }
    let start = len_end + 2;
    let end = start + len;
    if body.len() < end + 2 {
        return Ok(None);
    }
    // We HAVE end+2 bytes; if they are not the mandatory trailing CRLF the
    // frame is corrupt, not incomplete. Returning Ok(None) here let a bad
    // stream sit in the connection buffer and grow to the memory ceiling
    // - a protocol violation must be an error so the connection
    // is dropped.
    if &body[end..end + 2] != b"\r\n" {
        return Err(ParseError::Protocol("bulk string missing trailing CRLF"));
    }
    Ok(Some((Frame::Bulk(copied::<B>(&body[start..end])), end + 2)))
}

#[derive(Clone, Copy)]
enum AggKind {
    Array,
    Set,
    Push,
    Map,
}

impl AggKind {
    fn of(marker: u8) -> Option<Self> {
        match marker {
            b'*' => Some(Self::Array),
            b'%' => Some(Self::Map),
            b'~' => Some(Self::Set),
            b'>' => Some(Self::Push),
            _ => None,
        }
    }
}

/// What an aggregate header line declares.
pub(crate) enum Header {
    /// `*-1`: a whole frame, RESP2's null array.
    Null,
    /// How many frames follow on the wire: 2N for a map of N pairs.
    Frames(usize),
}

/// The header of the aggregate `marker` opens, read from `line` (the bytes
/// between the marker and the CRLF). `None` when `marker` opens no aggregate.
pub(crate) fn aggregate_header(marker: u8, line: &[u8]) -> Option<Result<Header, ParseError>> {
    AggKind::of(marker).map(|kind| header(line, kind))
}

fn header(line: &[u8], kind: AggKind) -> Result<Header, ParseError> {
    let len_str = std::str::from_utf8(line).map_err(|_| ParseError::InvalidUtf8)?;
    let count: i64 = len_str
        .parse()
        .map_err(|_| ParseError::InvalidInteger(len_str.to_string()))?;
    if count == -1 {
        // Only Array has a RESP2 null form (*-1). Map/Set/Push don't.
        if matches!(kind, AggKind::Array) {
            return Ok(Header::Null);
        }
        return Err(ParseError::InvalidLength(-1));
    }
    let Ok(count) = usize::try_from(count) else {
        return Err(ParseError::InvalidLength(count));
    };
    if count > MAX_AGGREGATE_LEN {
        return Err(ParseError::AggregateTooLarge(count));
    }
    // Map encodes N key-value pairs as 2N frames on the wire.
    Ok(Header::Frames(if matches!(kind, AggKind::Map) {
        count * 2
    } else {
        count
    }))
}

/// Whether `marker` opens a frame of any kind.
pub(crate) fn is_marker(marker: u8) -> bool {
    matches!(
        marker,
        b'+' | b'-' | b':' | b'$' | b'_' | b'#' | b',' | b'!' | b'=' | b'('
    ) || AggKind::of(marker).is_some()
}

fn parse_aggregate<const B: bool>(body: &[u8], kind: AggKind, depth: usize) -> ParseResult {
    let Some(len_end) = find_crlf(body) else {
        return Ok(None);
    };
    let frame_count = match header(&body[..len_end], kind)? {
        Header::Null => return Ok(Some((Frame::Null, len_end + 2))),
        Header::Frames(n) => n,
    };
    let count = if matches!(kind, AggKind::Map) {
        frame_count / 2
    } else {
        frame_count
    };
    let mut consumed = len_end + 2;
    let mut items = Vec::with_capacity(prealloc(frame_count, body.len() - consumed));
    for _ in 0..frame_count {
        match parse_frame_depth::<B>(&body[consumed..], depth + 1)? {
            None => return Ok(None),
            Some((frame, n)) => {
                items.push(frame);
                consumed += n;
            }
        }
    }
    let frame = match kind {
        AggKind::Array => Frame::Array(items),
        AggKind::Set => Frame::Set(items),
        AggKind::Push => Frame::Push(items),
        AggKind::Map => {
            let mut pairs = Vec::with_capacity(prealloc(count, consumed));
            let mut iter = items.into_iter();
            while let Some(k) = iter.next() {
                // frame_count = 2 * count, so the value is always present.
                let v = iter.next().expect("map produces 2N frames by construction");
                pairs.push((k, v));
            }
            Frame::Map(pairs)
        }
    };
    Ok(Some((frame, consumed)))
}

fn parse_null_resp3(body: &[u8]) -> ParseResult {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    if end != 0 {
        return Err(ParseError::UnexpectedPayload);
    }
    Ok(Some((Frame::Null, 2)))
}

fn parse_boolean(body: &[u8]) -> ParseResult {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    let value = match &body[..end] {
        b"t" => true,
        b"f" => false,
        other => return Err(ParseError::InvalidBoolean(other.to_vec())),
    };
    Ok(Some((Frame::Boolean(value), end + 2)))
}

fn parse_double(body: &[u8]) -> ParseResult {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    let s = std::str::from_utf8(&body[..end]).map_err(|_| ParseError::InvalidUtf8)?;
    // f64::from_str accepts decimal, scientific, "inf", "-inf", "nan" - all
    // valid per the RESP3 spec for the double type.
    let v: f64 = s
        .parse()
        .map_err(|_| ParseError::InvalidDouble(s.to_string()))?;
    Ok(Some((Frame::Double(v), end + 2)))
}

fn parse_blob_error<const B: bool>(body: &[u8]) -> ParseResult {
    let Some(len_end) = find_crlf(body) else {
        return Ok(None);
    };
    let len_str = std::str::from_utf8(&body[..len_end]).map_err(|_| ParseError::InvalidUtf8)?;
    let len: i64 = len_str
        .parse()
        .map_err(|_| ParseError::InvalidInteger(len_str.to_string()))?;
    let Ok(len) = usize::try_from(len) else {
        return Err(ParseError::InvalidLength(len));
    };
    if len > MAX_BULK_LEN {
        return Err(ParseError::BulkTooLarge(len));
    }
    let start = len_end + 2;
    let end = start + len;
    if body.len() < end + 2 {
        return Ok(None);
    }
    if &body[end..end + 2] != b"\r\n" {
        return Err(ParseError::Protocol(
            "length-prefixed frame missing trailing CRLF",
        ));
    }
    let payload = std::str::from_utf8(&body[start..end]).map_err(|_| ParseError::InvalidUtf8)?;
    // Convention: "<CODE> <message>". Empty message if no space.
    let (code, message) = payload.find(' ').map_or_else(
        || (owned::<B>(payload), String::new()),
        |idx| (owned::<B>(&payload[..idx]), owned::<B>(&payload[idx + 1..])),
    );
    Ok(Some((Frame::BlobError { code, message }, end + 2)))
}

fn parse_verbatim<const B: bool>(body: &[u8]) -> ParseResult {
    let Some(len_end) = find_crlf(body) else {
        return Ok(None);
    };
    let len_str = std::str::from_utf8(&body[..len_end]).map_err(|_| ParseError::InvalidUtf8)?;
    let len: i64 = len_str
        .parse()
        .map_err(|_| ParseError::InvalidInteger(len_str.to_string()))?;
    let Ok(len) = usize::try_from(len) else {
        return Err(ParseError::InvalidLength(len));
    };
    if len > MAX_BULK_LEN {
        return Err(ParseError::BulkTooLarge(len));
    }
    if len < 4 {
        // Need at least 3-char format + ':' separator.
        return Err(ParseError::InvalidVerbatim);
    }
    let start = len_end + 2;
    let end = start + len;
    if body.len() < end + 2 {
        return Ok(None);
    }
    if &body[end..end + 2] != b"\r\n" {
        return Err(ParseError::Protocol(
            "length-prefixed frame missing trailing CRLF",
        ));
    }
    if body[start + 3] != b':' {
        return Err(ParseError::InvalidVerbatim);
    }
    let fmt = [body[start], body[start + 1], body[start + 2]];
    let data = copied::<B>(&body[start + 4..end]);
    Ok(Some((Frame::Verbatim { fmt, data }, end + 2)))
}

fn parse_big_number<const B: bool>(body: &[u8]) -> ParseResult {
    let Some(end) = find_crlf(body) else {
        return Ok(None);
    };
    let s = std::str::from_utf8(&body[..end]).map_err(|_| ParseError::InvalidUtf8)?;
    let bytes = s.as_bytes();
    let valid = match bytes.first() {
        Some(b'-' | b'+') => bytes.len() > 1 && bytes[1..].iter().all(u8::is_ascii_digit),
        Some(_) => bytes.iter().all(u8::is_ascii_digit),
        None => false,
    };
    if !valid {
        return Err(ParseError::InvalidInteger(s.to_string()));
    }
    Ok(Some((Frame::BigNumber(owned::<B>(s)), end + 2)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An aggregate header is eight bytes and the count in it is a CLAIM.
    /// Reserving for the claim would let `*1048576\r\n` buy a million slots,
    /// one per nesting level, live at once and rebuilt on every read of a
    /// connection that never completes the frame - megabytes of heap from a
    /// few hundred bytes of input, and the connection buffer's own ceiling
    /// never sees them because they are not in the buffer.
    ///
    /// Reserve for the bytes that ARRIVED. Nothing declared can arrive in
    /// fewer than three bytes per element, so the input still buffered is
    /// itself the bound.
    /// A line ends at the first CR LF pair, not at a lone CR or a lone LF: the
    /// bytes before it are the line, the pair is consumed with it.
    #[test]
    fn a_line_ends_at_the_first_cr_lf_pair() {
        let simple = |w: &[u8]| parse_frame(w).unwrap().unwrap();
        assert_eq!(simple(b"+a\nb\r\n"), (Frame::Simple("a\nb".into()), 6));
        assert_eq!(simple(b"+a\rb\r\n"), (Frame::Simple("a\rb".into()), 6));
        assert_eq!(simple(b"+a\r\nb\r\n"), (Frame::Simple("a".into()), 4));
        assert_eq!(parse_frame(b"+a\nb").unwrap(), None, "no pair yet");
        assert!(
            parse_frame(b":1\n2\r\n").is_err(),
            "the integer's line holds a lone LF"
        );
    }

    #[test]
    fn a_resp3_aggregate_preallocates_only_for_bytes_that_arrived() {
        // A million elements claimed, nothing behind the header.
        assert_eq!(prealloc(MAX_AGGREGATE_LEN, 0), 0);
        // Thirty bytes of input can hold at most ten frames, whatever the
        // header says.
        assert_eq!(prealloc(MAX_AGGREGATE_LEN, 30), 10);
        // The `PREALLOC_CAP` ceiling still applies when plenty has arrived.
        assert_eq!(prealloc(MAX_AGGREGATE_LEN, 1 << 20), PREALLOC_CAP);
        // And an honest small aggregate is not made slower: it gets exactly
        // what it asked for.
        assert_eq!(prealloc(3, 1024), 3);

        // The same rule seen through the parser: a real, complete aggregate
        // comes back with a Vec sized for its elements, not for a claim.
        let Some((Frame::Array(items), _)) = parse_frame(b"*3\r\n:1\r\n:2\r\n:3\r\n").unwrap()
        else {
            panic!("expected an array of three");
        };
        assert_eq!(items.len(), 3);
        assert!(
            items.capacity() <= PREALLOC_CAP,
            "capacity {} came from the header, not the bytes",
            items.capacity()
        );

        // And the malicious header, end to end: a million claimed with eight
        // bytes of body is incomplete, and must not have bought a million
        // slots on the way to saying so.
        assert!(parse_frame(b"*1048576\r\n:1\r\n").unwrap().is_none());
    }

    fn done(input: &[u8]) -> (Frame, usize) {
        parse_frame(input)
            .expect("parse must succeed")
            .expect("frame must be complete")
    }

    #[test]
    fn simple_string_ok() {
        let (f, n) = done(b"+OK\r\n");
        assert_eq!(f, Frame::Simple("OK".into()));
        assert_eq!(n, 5);
    }

    #[test]
    fn simple_string_with_payload() {
        let (f, _) = done(b"+PONG message body\r\n");
        assert_eq!(f, Frame::Simple("PONG message body".into()));
    }

    #[test]
    fn error_line() {
        let (f, _) = done(b"-ERR unknown command\r\n");
        assert_eq!(f, Frame::Error("ERR unknown command".into()));
    }

    #[test]
    fn integer_positive() {
        let (f, n) = done(b":1234\r\n");
        assert_eq!(f, Frame::Integer(1234));
        assert_eq!(n, 7);
    }

    #[test]
    fn integer_negative() {
        let (f, _) = done(b":-42\r\n");
        assert_eq!(f, Frame::Integer(-42));
    }

    #[test]
    fn integer_zero() {
        let (f, _) = done(b":0\r\n");
        assert_eq!(f, Frame::Integer(0));
    }

    #[test]
    fn bulk_string() {
        let (f, n) = done(b"$5\r\nhello\r\n");
        assert_eq!(f, Frame::Bulk(Bytes::from_static(b"hello")));
        assert_eq!(n, 11);
    }

    #[test]
    fn bulk_empty() {
        let (f, n) = done(b"$0\r\n\r\n");
        assert_eq!(f, Frame::Bulk(Bytes::new()));
        assert_eq!(n, 6);
    }

    #[test]
    fn bulk_with_binary_payload() {
        let raw: &[u8] = b"$5\r\n\x00\x01\x02\x03\x04\r\n";
        let (f, _) = done(raw);
        assert_eq!(f, Frame::Bulk(Bytes::from_static(&[0u8, 1, 2, 3, 4])));
    }

    #[test]
    fn null_bulk_resp2() {
        let (f, n) = done(b"$-1\r\n");
        assert_eq!(f, Frame::Null);
        assert_eq!(n, 5);
    }

    #[test]
    fn array_simple_two_items() {
        let (f, _) = done(b"*2\r\n+OK\r\n:7\r\n");
        assert_eq!(
            f,
            Frame::Array(vec![Frame::Simple("OK".into()), Frame::Integer(7)])
        );
    }

    #[test]
    fn array_empty() {
        let (f, _) = done(b"*0\r\n");
        assert_eq!(f, Frame::Array(vec![]));
    }

    #[test]
    fn array_null_resp2() {
        let (f, _) = done(b"*-1\r\n");
        assert_eq!(f, Frame::Null);
    }

    #[test]
    fn array_of_bulks() {
        let raw = b"*3\r\n$3\r\nGET\r\n$3\r\nfoo\r\n$0\r\n\r\n";
        let (f, _) = done(raw);
        let Frame::Array(items) = f else {
            panic!("expected Array");
        };
        assert_eq!(items.len(), 3);
        assert_eq!(items[0], Frame::Bulk(Bytes::from_static(b"GET")));
        assert_eq!(items[1], Frame::Bulk(Bytes::from_static(b"foo")));
        assert_eq!(items[2], Frame::Bulk(Bytes::new()));
    }

    #[test]
    fn array_nested() {
        let (f, _) = done(b"*2\r\n*1\r\n:1\r\n+OK\r\n");
        let Frame::Array(items) = f else {
            panic!("expected Array");
        };
        assert_eq!(items[0], Frame::Array(vec![Frame::Integer(1)]));
        assert_eq!(items[1], Frame::Simple("OK".into()));
    }

    #[test]
    fn empty_input_returns_none() {
        assert_eq!(parse_frame(b"").unwrap(), None);
    }

    #[test]
    fn partial_simple_returns_none() {
        assert_eq!(parse_frame(b"+OK\r").unwrap(), None);
    }

    #[test]
    fn partial_bulk_payload_returns_none() {
        assert_eq!(parse_frame(b"$5\r\nhel").unwrap(), None);
    }

    #[test]
    fn partial_bulk_missing_trailing_crlf_returns_none() {
        assert_eq!(parse_frame(b"$5\r\nhello").unwrap(), None);
    }

    #[test]
    fn partial_array_with_only_one_child_returns_none() {
        assert_eq!(parse_frame(b"*2\r\n+OK\r\n").unwrap(), None);
    }

    #[test]
    fn malformed_integer_errors() {
        assert!(matches!(
            parse_frame(b":notanumber\r\n").unwrap_err(),
            ParseError::InvalidInteger(_)
        ));
    }

    #[test]
    fn invalid_bulk_length_negative_errors() {
        assert!(matches!(
            parse_frame(b"$-2\r\n").unwrap_err(),
            ParseError::InvalidLength(-2)
        ));
    }

    #[test]
    fn max_bulk_len_is_64_mib() {
        // A silent bump toward a 512 MiB default must fail this test.
        assert_eq!(MAX_BULK_LEN, 64 * 1024 * 1024);
    }

    #[test]
    fn bulk_length_over_max_errors() {
        let header = format!("${}\r\n", MAX_BULK_LEN + 1);
        assert!(matches!(
            parse_frame(header.as_bytes()).unwrap_err(),
            ParseError::BulkTooLarge(len) if len == MAX_BULK_LEN + 1
        ));
    }

    #[test]
    fn bulk_length_at_max_is_not_rejected_as_too_large() {
        // Only the header is sent; the body is intentionally absent, so the
        // length check must pass and the parser must report "incomplete"
        // rather than the too-large error.
        let header = format!("${}\r\n", MAX_BULK_LEN);
        assert_eq!(parse_frame(header.as_bytes()).unwrap(), None);
    }

    #[test]
    fn aggregate_too_large_errors() {
        let big = format!("*{}\r\n", MAX_AGGREGATE_LEN + 1);
        assert!(matches!(
            parse_frame(big.as_bytes()).unwrap_err(),
            ParseError::AggregateTooLarge(_)
        ));
    }

    #[test]
    fn consumed_bytes_track_correctly_across_frames() {
        // The caller uses the returned `n` to advance into the next frame.
        let buf: &[u8] = b"+OK\r\n:5\r\n";
        let (f1, n1) = done(buf);
        assert_eq!(f1, Frame::Simple("OK".into()));
        assert_eq!(n1, 5);
        let (f2, n2) = done(&buf[n1..]);
        assert_eq!(f2, Frame::Integer(5));
        assert_eq!(n2, 4);
        assert_eq!(n1 + n2, buf.len());
    }

    // ── RESP3 ──────────────────────────────────────────────────────────────

    #[test]
    fn null_resp3() {
        let (f, n) = done(b"_\r\n");
        assert_eq!(f, Frame::Null);
        assert_eq!(n, 3);
    }

    #[test]
    fn null_resp3_with_junk_errors() {
        assert_eq!(
            parse_frame(b"_x\r\n").unwrap_err(),
            ParseError::UnexpectedPayload
        );
    }

    #[test]
    fn boolean_true() {
        let (f, n) = done(b"#t\r\n");
        assert_eq!(f, Frame::Boolean(true));
        assert_eq!(n, 4);
    }

    #[test]
    fn boolean_false() {
        let (f, _) = done(b"#f\r\n");
        assert_eq!(f, Frame::Boolean(false));
    }

    #[test]
    fn boolean_invalid_payload_errors() {
        assert!(matches!(
            parse_frame(b"#x\r\n").unwrap_err(),
            ParseError::InvalidBoolean(_)
        ));
    }

    #[test]
    fn double_decimal() {
        let (f, _) = done(b",2.5\r\n");
        let Frame::Double(v) = f else {
            panic!("expected Double");
        };
        assert!((v - 2.5).abs() < 1e-9);
    }

    #[test]
    fn double_integer_like() {
        let (f, _) = done(b",42\r\n");
        assert_eq!(f, Frame::Double(42.0));
    }

    #[test]
    fn double_negative() {
        let (f, _) = done(b",-1.5\r\n");
        assert_eq!(f, Frame::Double(-1.5));
    }

    #[test]
    fn double_inf() {
        let (f, _) = done(b",inf\r\n");
        let Frame::Double(v) = f else {
            panic!("expected Double");
        };
        assert!(v.is_infinite() && v > 0.0);
    }

    #[test]
    fn double_neg_inf() {
        let (f, _) = done(b",-inf\r\n");
        let Frame::Double(v) = f else {
            panic!("expected Double");
        };
        assert!(v.is_infinite() && v < 0.0);
    }

    #[test]
    fn double_nan() {
        let (f, _) = done(b",nan\r\n");
        let Frame::Double(v) = f else {
            panic!("expected Double");
        };
        assert!(v.is_nan());
    }

    #[test]
    fn double_invalid_errors() {
        assert!(matches!(
            parse_frame(b",abc\r\n").unwrap_err(),
            ParseError::InvalidDouble(_)
        ));
    }

    #[test]
    fn map_two_entries() {
        let raw = b"%2\r\n+k1\r\n+v1\r\n+k2\r\n:42\r\n";
        let (f, _) = done(raw);
        let Frame::Map(pairs) = f else {
            panic!("expected Map");
        };
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, Frame::Simple("k1".into()));
        assert_eq!(pairs[0].1, Frame::Simple("v1".into()));
        assert_eq!(pairs[1].0, Frame::Simple("k2".into()));
        assert_eq!(pairs[1].1, Frame::Integer(42));
    }

    #[test]
    fn map_empty() {
        let (f, _) = done(b"%0\r\n");
        assert_eq!(f, Frame::Map(vec![]));
    }

    #[test]
    fn map_rejects_resp2_null() {
        // %-1 is not valid: Map has no null form in RESP3.
        assert_eq!(
            parse_frame(b"%-1\r\n").unwrap_err(),
            ParseError::InvalidLength(-1)
        );
    }

    #[test]
    fn partial_map_returns_none() {
        // 2 pairs declared (4 frames), only 3 fully present.
        assert_eq!(parse_frame(b"%2\r\n+k1\r\n+v1\r\n+k2\r\n").unwrap(), None);
    }

    #[test]
    fn set_three_items() {
        let raw = b"~3\r\n+a\r\n+b\r\n+c\r\n";
        let (f, _) = done(raw);
        assert_eq!(
            f,
            Frame::Set(vec![
                Frame::Simple("a".into()),
                Frame::Simple("b".into()),
                Frame::Simple("c".into()),
            ])
        );
    }

    #[test]
    fn set_rejects_resp2_null() {
        assert_eq!(
            parse_frame(b"~-1\r\n").unwrap_err(),
            ParseError::InvalidLength(-1)
        );
    }

    #[test]
    fn push_notification() {
        let raw = b">2\r\n+job\r\n+done\r\n";
        let (f, _) = done(raw);
        assert_eq!(
            f,
            Frame::Push(vec![
                Frame::Simple("job".into()),
                Frame::Simple("done".into()),
            ])
        );
    }

    #[test]
    fn blob_error_with_code_and_message() {
        let raw = b"!21\r\nSYNTAX invalid syntax\r\n";
        let (f, _) = done(raw);
        assert_eq!(
            f,
            Frame::BlobError {
                code: "SYNTAX".into(),
                message: "invalid syntax".into(),
            }
        );
    }

    #[test]
    fn blob_error_code_only() {
        let raw = b"!4\r\nFAIL\r\n";
        let (f, _) = done(raw);
        assert_eq!(
            f,
            Frame::BlobError {
                code: "FAIL".into(),
                message: String::new(),
            }
        );
    }

    #[test]
    fn verbatim_string() {
        let raw = b"=15\r\ntxt:Some string\r\n";
        let (f, _) = done(raw);
        assert_eq!(
            f,
            Frame::Verbatim {
                fmt: *b"txt",
                data: Bytes::from_static(b"Some string"),
            }
        );
    }

    #[test]
    fn verbatim_missing_colon_errors() {
        // "abc!body" has no ':' at position 3.
        let raw = b"=8\r\nabc!body\r\n";
        assert_eq!(parse_frame(raw).unwrap_err(), ParseError::InvalidVerbatim);
    }

    #[test]
    fn verbatim_too_short_errors() {
        // Needs at least 4 bytes (3-char fmt + ':').
        let raw = b"=2\r\nab\r\n";
        assert_eq!(parse_frame(raw).unwrap_err(), ParseError::InvalidVerbatim);
    }

    #[test]
    fn big_number_positive() {
        let (f, _) = done(b"(31337\r\n");
        assert_eq!(f, Frame::BigNumber("31337".into()));
    }

    #[test]
    fn big_number_negative() {
        let (f, _) = done(b"(-100\r\n");
        assert_eq!(f, Frame::BigNumber("-100".into()));
    }

    #[test]
    fn big_number_beyond_i64() {
        // Beyond i64::MAX: must still parse as a string.
        let (f, _) = done(b"(99999999999999999999999999999\r\n");
        assert_eq!(f, Frame::BigNumber("99999999999999999999999999999".into()));
    }

    #[test]
    fn big_number_invalid_errors() {
        assert!(matches!(
            parse_frame(b"(abc\r\n").unwrap_err(),
            ParseError::InvalidInteger(_)
        ));
    }

    #[test]
    fn nested_resp3_in_map() {
        // VSEARCH-style result: map with double scores and set of payloads.
        let raw = b"%2\r\n+score\r\n,0.95\r\n+ok\r\n#t\r\n";
        let (f, _) = done(raw);
        let Frame::Map(pairs) = f else {
            panic!("expected Map");
        };
        assert_eq!(pairs[0].0, Frame::Simple("score".into()));
        let Frame::Double(v) = pairs[0].1 else {
            panic!("expected Double");
        };
        assert!((v - 0.95).abs() < 1e-9);
        assert_eq!(pairs[1].0, Frame::Simple("ok".into()));
        assert_eq!(pairs[1].1, Frame::Boolean(true));
    }

    #[test]
    fn deep_nesting_errors_instead_of_overflowing() {
        // A stream of nested array headers (`*1` = "array of one element", which
        // is itself an array...) would recurse without bound. The depth limit
        // must turn this into an error, not a stack overflow / process abort.
        let mut raw = Vec::new();
        for _ in 0..(MAX_NESTING_DEPTH + 16) {
            raw.extend_from_slice(b"*1\r\n");
        }
        assert!(matches!(
            parse_frame(&raw).unwrap_err(),
            ParseError::NestingTooDeep(_)
        ));
        // A legitimately deep-but-bounded frame still parses.
        let mut ok = Vec::new();
        for _ in 0..8 {
            ok.extend_from_slice(b"*1\r\n");
        }
        ok.extend_from_slice(b":7\r\n");
        assert!(parse_frame(&ok).unwrap().is_some());
    }
}
