// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! RESP3 connection handler.
//!
//! Per-connection task that reads bytes from a TCP socket into a `FrameDecoder`,
//! parses them into `Command`s, dispatches to the `ShardSet`, encodes the
//! response back via `encode_frame`, and writes to the socket.
//!
//! Mirrors the binary-protocol `handler.rs` but speaks Redis wire (RESP2/RESP3).
//! New connections default to RESP2 until `HELLO 3` upgrades them.
//!
//! The protocol and KV commands:
//! - `HELLO [version [AUTH user pass] [SETNAME name]]` - protocol negotiation.
//! - `PING [msg]` / `ECHO msg` - protocol-only.
//! - `GET key` / `SET key value` / `DEL key [key ...]` / `EXISTS key [key ...]`.
//! - `SELECT 0` accepted as no-op (driver compat), `SELECT N>0` rejected.
//!
//! In this file, in order: tenant scoping and sign-in, reply bounds and read
//! credits, dispatch, the `SKEG.*` vector and admin commands, the KV commands,
//! then the tests.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tracing::{debug, warn};

use skeg_core::{BoundedGet, Durability};
use skeg_resp3::{
    Command, ConnectionState, Frame, FrameDecoder, encode_frame, handle_echo, handle_ping,
    parse_command,
};
use skeg_vector::QuantKind;
use skeg_vector::Space;
use skeg_vector::contract::{ContractChange, GraphKind, IndexContract};

use crate::index_settings::{IndexBase, IndexSettings};

use crate::failpoint::IngressFailpoint;
use crate::ingress::{ConnectionBudget, HeldForWork};
use crate::payload::parse_filter;
use crate::shard::Persistence;
use crate::shard::ShardSet;
use crate::tenant::{Admission, AnonymousPolicy, CommandKind, TenantBackend, TenantId};

/// Format a VINDEX name with the tenant scope. `TenantId::ZERO` returns the
/// raw name (single-tenant deployments stay byte-identical to pre-tenancy).
fn scoped_vindex_name(tenant: TenantId, name: &str) -> String {
    if tenant.is_zero() {
        name.to_string()
    } else {
        format!("{tenant}::{name}")
    }
}

/// The inverse of [`scoped_vindex_name`]: the name a client of `tenant` sees
/// for a scoped name the shard reported. A name that does not carry this
/// tenant's prefix is not this tenant's to see and comes back redacted
/// (an authenticated client read
/// `<tenant-hex>::docs` in `NotFound` and DimMismatch;: the
/// mismatch fell open).
fn public_vindex_name(tenant: TenantId, scoped: &str) -> String {
    if tenant.is_zero() {
        return scoped.to_owned();
    }
    let prefix = format!("{tenant}::");
    match scoped.strip_prefix(&prefix) {
        Some(public) => public.to_owned(),
        // Not this tenant's name. The boundary upstream should make this
        // unreachable; if it is reached, the name is not shown: the client
        // learns nothing about another tenant, and the log says the
        // invariant broke (this fell open).
        None => {
            warn!(tenant = %tenant, scoped, "an error named an index outside the tenant's scope");
            "<redacted>".to_owned()
        }
    }
}

/// Delay applied before returning a failed-auth error, to throttle online
/// password guessing on the HELLO/AUTH path (which bypasses the `QoS` gate).
const AUTH_FAIL_PENALTY: Duration = Duration::from_secs(1);

/// Rolling window over which failed auth attempts from one source IP are
/// counted, and the count that trips the block for the rest of the window.
/// HELLO/AUTH bypass the `QoS` admission gate, so this shared per-IP counter is
/// the throttle that survives reconnects (the per-connection tarpit alone does
/// not): a flood that opens a fresh connection per guess still lands here.
const AUTH_FAIL_WINDOW: Duration = Duration::from_secs(30);
const AUTH_FAIL_MAX: u32 = 5;

struct AuthFail {
    count: u32,
    window_start: Instant,
}

/// Failed-auth counters keyed by source IP. Process-global so every connection
/// task shares it. Small: only IPs with recent failures, pruned as they expire.
fn auth_failures() -> &'static Mutex<HashMap<IpAddr, AuthFail>> {
    static M: OnceLock<Mutex<HashMap<IpAddr, AuthFail>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}

/// True if `ip` has hit `AUTH_FAIL_MAX` failures inside the current window.
fn auth_is_blocked(ip: IpAddr) -> bool {
    let now = Instant::now();
    let map = auth_failures()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(&ip).is_some_and(|r| {
        now.duration_since(r.window_start) < AUTH_FAIL_WINDOW && r.count >= AUTH_FAIL_MAX
    })
}

/// Record one failed attempt from `ip`, starting a fresh window if the last one
/// elapsed. Opportunistically drops entries whose window has expired so the map
/// cannot grow without bound.
fn auth_record_failure(ip: IpAddr) {
    let now = Instant::now();
    let mut map = auth_failures()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.retain(|_, r| now.duration_since(r.window_start) < AUTH_FAIL_WINDOW);
    let entry = map.entry(ip).or_insert(AuthFail {
        count: 0,
        window_start: now,
    });
    if now.duration_since(entry.window_start) >= AUTH_FAIL_WINDOW {
        entry.count = 0;
        entry.window_start = now;
    }
    entry.count = entry.count.saturating_add(1);
}

/// Clear an IP's counter after a successful login.
fn auth_clear(ip: IpAddr) {
    auth_failures()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&ip);
}

/// Per-connection input-buffer ceiling. The parser only yields a frame once
/// the whole aggregate is buffered, so this is a *frame* cap, not a bulk cap:
/// the largest legitimate frame is a `SKEG.VMSET` at its vector cap
/// (`MAX_VMSET_BYTES`) plus its ids and payload bulks, each bounded by
/// `MAX_BULK_LEN`, plus framing headroom. Caps how much a single connection
/// can pin while a frame is mid-flight, so a desynced or dribbled
/// never-completing frame cannot grow the buffer without bound (and N
/// connections cannot each pin more than this).
pub(crate) const MAX_CONN_BUFFER: usize = MAX_VMSET_BYTES + skeg_resp3::MAX_BULK_LEN + (1 << 20);

/// Reject the tenant-scope separator in a client-supplied index name, then
/// scope it. `::` is reserved for tenant scoping and is the only way a tenant
/// prefix enters a name; without this guard an anonymous (`ZERO`) connection
/// could pass `"<victim-tenant-hex>::idx"` and have `scoped_vindex_name` return
/// it verbatim, reaching another tenant's index (read/write/drop). Every vector
/// op scopes through this helper so none can forget the check.
fn scope_vindex_or_reject(tenant: TenantId, raw_name: &str) -> Result<String, Frame> {
    if raw_name.contains("::") {
        return Err(Frame::Error(
            "ERR VINDEX name must not contain '::' (reserved for tenant scoping)".into(),
        ));
    }
    // The name flows into `dir.join(format!("vindex-{name}"))` for create /
    // File::create / remove_dir_all. Without this, a crafted name escapes the
    // data dir: VINDEX.CREATE "../../x" writes outside it and VINDEX.DROP
    // "../../victim" would recursively delete an arbitrary writable dir. Allow
    // only a safe filename charset; reject empties, over-long, and any path
    // separator, parent ref, or control byte.
    let ok = !raw_name.is_empty()
        && raw_name.len() <= crate::shard::MAX_VINDEX_NAME
        && raw_name != "."
        && raw_name != ".."
        && !raw_name.contains("..")
        && raw_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if !ok {
        return Err(Frame::Error(format!(
            "ERR VINDEX name: 1-{} bytes, [A-Za-z0-9._-] only, no '..'",
            crate::shard::MAX_VINDEX_NAME
        )));
    }
    // The limit is the scoped name's: a tenant's prefix takes from it.
    let scoped = scoped_vindex_name(tenant, raw_name);
    if scoped.len() > crate::shard::MAX_VINDEX_NAME {
        let most = crate::shard::MAX_VINDEX_NAME - (scoped.len() - raw_name.len());
        return Err(Frame::Error(format!(
            "ERR VINDEX name: at most {most} bytes for an authenticated tenant"
        )));
    }
    Ok(scoped)
}

/// A key in its stored form: `owner(16) ‖ key`, the owner the connection's
/// tenant, sixteen zero bytes for the anonymous one (`skeg_core::keyspace`).
/// Constructed only via `scope_key`; every shard call site goes through
/// `.as_bytes()`, so a path that forgets the owner does not type-check.
#[derive(Debug, Clone)]
struct ScopedKey {
    bytes: Bytes,
    tenant: TenantId,
}

impl ScopedKey {
    fn as_bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// The owning tenant id as a `u128`, for per-tenant cache accounting: the
    /// same owner the key's first sixteen bytes name, `0` for the anonymous.
    fn accounting_tenant(&self) -> u128 {
        tenant_u128(self.tenant)
    }
}

/// The stored form of `key` for `tenant`. The owner is in the key, whatever
/// tenants are bound: the anonymous subject's `T ‖ k` is never T's `k`.
fn scope_key(tenant: TenantId, key: &Bytes) -> ScopedKey {
    ScopedKey {
        bytes: Bytes::from(skeg_core::keyspace::stored(tenant_u128(tenant), key)),
        tenant,
    }
}

/// How much spare decoder capacity to reserve before the next socket read.
///
/// A few KiB while idle or between frames (`buffered == 0`): an accepted-but-
/// silent connection must not pin real memory just for existing, and the
/// connection semaphore's default limit means there can be hundreds of these
/// at once. Once a frame is mid-flight (`buffered > 0` - a partial read left
/// bytes the decoder hasn't parsed yet), reserve the large chunk so a
/// pipelined burst still buffers many frames per syscall instead of
/// serializing one-frame-per-read.
pub(crate) fn read_reserve(buffered: usize) -> usize {
    if buffered == 0 { 4096 } else { 256 * 1024 }
}

/// The capacity the next read runs in, `buf` holding `len` bytes in
/// `capacity`, the connection allowed `ceiling`: what the read loop charges
/// for before the buffer gets there.
///
/// The room already there is read into first: a few KiB of it, or whatever
/// is left once the buffer is at its ceiling. Otherwise the buffer at least
/// doubles, so a frame arriving in small reads is copied an amortised constant
/// number of times, and never past the ceiling unless one more byte would be:
/// a frame that does not fit the allowance is the only one refused for it.
pub(crate) fn read_capacity(len: usize, capacity: usize, ceiling: usize) -> usize {
    let spare = capacity - len;
    if spare >= read_reserve(0) || (spare > 0 && capacity >= ceiling) {
        return capacity;
    }
    len.saturating_add(read_reserve(len))
        .max(capacity.saturating_mul(2))
        .min(ceiling)
        .max(len + 1)
        .max(capacity)
}

/// The most a connection allowed `allowance` bytes may grow its read buffer
/// to, `queued` bytes of replies in flight beside it: what its charge, rounded
/// to whole chunks, still fits.
pub(crate) fn read_ceiling(allowance: u64, queued: usize) -> usize {
    usize::try_from(crate::ingress::chargeable(allowance) / crate::ingress::PARSE_FACTOR)
        .unwrap_or(usize::MAX)
        .saturating_sub(queued)
}

/// Grow `buf` to exactly `to`, keeping its bytes; nothing if it is there already.
///
/// `BytesMut::reserve` grows through `Vec::reserve`, which may double the
/// allocation past what [`read_capacity`] charged for: a frame would then be
/// refused by the check after the read for a size it was within.
pub(crate) fn grow_for_read(buf: &mut BytesMut, to: usize) {
    if buf.capacity() >= to {
        return;
    }
    let mut grown = BytesMut::with_capacity(to);
    grown.extend_from_slice(buf);
    *buf = grown;
}

/// Give back the large chunk once the buffer is fully drained. `BytesMut`
/// keeps its allocation across `split_to`, so without this a connection that
/// bursted once - or sent a single byte and went quiet - would hold 256 KiB
/// for its whole life, and `read_reserve`'s idle figure would only be true
/// for sockets that never sent anything.
pub(crate) fn trim_idle(buf: &mut BytesMut) {
    if buf.is_empty() && buf.capacity() > 64 * 1024 {
        *buf = BytesMut::with_capacity(4096);
    }
}

/// A component's backing, from where its bytes are: `heap` when none are
/// mapped (no bytes at all included), `pageable` when all are, `mixed` when
/// its segments are some of each.
fn backing(heap: u64, mapped: u64) -> &'static str {
    match (heap, mapped) {
        (_, 0) => "heap",
        (0, _) => "pageable",
        _ => "mixed",
    }
}

const SKEG_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The capabilities map of this process, built from the constants the
/// handlers enforce and the configuration this process runs with: see
/// `crate::capabilities`. `tenant` is the asking connection's: a tenant's
/// scope shortens the names it may create.
fn server_capabilities(
    shards: &ShardSet,
    tenant_backend: Option<&dyn TenantBackend>,
    tenant: TenantId,
) -> Frame {
    crate::capabilities::capabilities(crate::capabilities::ServerProfile {
        version: SKEG_VERSION,
        create_default_kind: shards
            .index_settings()
            .base(None)
            .ok()
            .and_then(|b| b.code.to_wire())
            .unwrap_or(DEFAULT_KIND_TQ2),
        max_dim: skeg_vector::MAX_VECTOR_DIM,
        max_k: crate::shard::MAX_VSEARCH_K,
        max_l: skeg_vector::MAX_L_SEARCH,
        vmset_max_items: MAX_VMSET_ITEMS,
        vmset_max_vector_bytes: MAX_VMSET_BYTES,
        payload_max_bytes: MAX_PAYLOAD_BYTES,
        index_name_max_bytes: crate::shard::MAX_VINDEX_NAME - scoped_vindex_name(tenant, "").len(),
        read_only: shards.is_read_only(),
        auth_supported: tenant_backend.is_some(),
        auth_required: tenant_backend
            .is_some_and(|b| matches!(b.anonymous_policy(), AnonymousPolicy::Strict)),
        memory_profile: shards.memory_profile(),
        graph_pageable: shards.placement().mmap_graph,
        codes_pageable: shards.placement().mmap_tier,
    })
}

/// Default durability for SET / DEL. `Kernel` survives process+kernel crash
/// without `F_FULLFSYNC` cost - same default as the binary protocol handler.
const DEFAULT_DURABILITY: Durability = Durability::Kernel;

/// Server-assigned connection id, monotonic across the process lifetime.
/// Exposed via HELLO response and (future) CLIENT ID.
static CONN_COUNTER: AtomicI64 = AtomicI64::new(1);

/// How much slack `frame_upper_bound` adds around one frame node's own
/// bytes: the type byte, the RESP length prefix, and the trailing CRLF (both
/// ends, for an aggregate). No legitimate skeg reply approaches this many
/// digits of length - it is chosen generous rather than exact, because it
/// bounds a RESERVATION, not the wire; `encode_frame` remains the only
/// source of truth for what is actually written.
const FRAME_NODE_OVERHEAD: usize = 32;

/// A tight upper bound on what `encode_frame` will write for `frame`,
/// computed by walking the `Frame` tree that dispatch already built -
/// without encoding it a second time. `Frame` already owns every byte it
/// will emit (a `Bulk`'s `Bytes`, an `Array`'s child frames), so THIS sum is
/// over data that is already resident, not a second fetch.
///
/// That is the limit of what this function buys, and it matters to say so
/// precisely: by the time a `Frame` exists, the store has already answered -
/// "no longer speculative" describes the SIZE, measured instead of
/// estimated, and says nothing about whether the bytes are already
/// allocated, because they are. `frame_upper_bound` reserves before
/// `encode_frame`'s buffer, the SECOND allocation a reply makes; it does
/// nothing about the FIRST, the fetch that built `Frame` in the first place
/// (`shards.vsearch` materialising every hit's payload as `Bytes`, before
/// this function or `flush_reply` ever runs). Reserving the first requires a
/// bound computable BEFORE that fetch - `reply_upper_bound` covers this for
/// every command whose worst case a request can name (`k`, `WITHPAYLOAD`, a
/// key count) - a mutation's bound additionally has to precede its commit,
/// a read's does not, but both need it before the store call, not after.
fn frame_upper_bound(frame: &Frame) -> usize {
    frame_bound(frame).unwrap_or(usize::MAX)
}

/// [`frame_upper_bound`] in checked arithmetic: `None` past `usize`.
fn frame_bound(frame: &Frame) -> Option<usize> {
    let payload = match frame {
        Frame::Simple(s) => s.len(),
        Frame::Error(s) => s.len(),
        Frame::Integer(_) => 20,
        Frame::Bulk(b) => b.len(),
        Frame::Null => 0,
        Frame::Array(items) | Frame::Set(items) | Frame::Push(items) => items
            .iter()
            .try_fold(0usize, |sum, f| sum.checked_add(frame_bound(f)?))?,
        Frame::BlobError { code, message } => {
            code.len().checked_add(message.len())?.checked_add(1)?
        }
        Frame::Boolean(_) => 1,
        Frame::Double(_) => 32,
        Frame::Map(pairs) => pairs.iter().try_fold(0usize, |sum, (k, v)| {
            sum.checked_add(frame_bound(k)?)?
                .checked_add(frame_bound(v)?)
        })?,
        Frame::Verbatim { data, .. } => data.len().checked_add(4)?,
        Frame::BigNumber(s) => s.len(),
    };
    payload.checked_add(FRAME_NODE_OVERHEAD)
}

/// Encode one reply into `out`, write it, and account for what it cost.
///
/// The reply buffer is a per-connection buffer exactly like the decoder's,
/// and it is budgeted like one - see `frame_upper_bound`, which this
/// reserves BEFORE `encode_frame` runs rather than after, so the governor
/// sees the peak coming instead of reading it off a `BytesMut` that already
/// grew to hold it. `other_capacity` is what the rest of this connection
/// holds (the decoder's buffer, plus any reply still queued ahead of this
/// one in the pipeline): the charge is the connection's whole footprint,
/// ingress and egress in one figure, because they are one socket's memory.
///
/// A reservation taken here can still be refused - the bound is an
/// ESTIMATE, taken without knowing whether other connections have since
/// filled the class - and when that happens the reply is written anyway and
/// the overshoot is COUNTED, not returned: by the time a `Frame` exists the
/// work behind it has already committed (a mutation's caller reserved its
/// own bound in `handle_connection_resp3` before that commit ran; a read
/// commits nothing), and withdrawing the answer now would be an error
/// raised past the point where undoing it is possible.
///
/// `frame_upper_bound` bounds the CONTENT `encode_frame` writes, not the
/// CAPACITY `out` ends up with - `BytesMut`'s growth doubles past what it
/// needs, so `out.capacity()` routinely overshoots the content it holds.
/// This does not reserve for that slack: the budget already charges
/// capacity, not length, at every OTHER call site for exactly the reason the
/// module doc gives (the allocation is what the process pays for), and here
/// too the true peak is `out.capacity()` - but re-reserving for it after the
/// fact would mean charging the SAME growth twice, once as an estimate and
/// once as the real thing, which only shrinks how much of the connection's
/// allowance is left for what happens next. `trim_idle` frees the real
/// allocation immediately after the write regardless of what the budget
/// charged for it, so the memory itself is never the thing left unaccounted.
async fn flush_reply(
    stream: &mut (impl tokio::io::AsyncWrite + Unpin),
    out: &mut BytesMut,
    frame: &Frame,
    version: skeg_resp3::ProtoVersion,
    budget: &mut ConnectionBudget,
    other_capacity: usize,
) -> bool {
    if budget
        .grow_to(other_capacity.saturating_add(frame_upper_bound(frame)))
        .is_err()
    {
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressReplyOverBudget);
    }
    out.clear();
    encode_frame(frame, version, out);
    let ok = stream.write_all(out).await.is_ok();
    // Given back immediately, not at the next read: `trim_idle` only fires on
    // an EMPTY buffer, and `out` is only empty between replies - which is
    // exactly now.
    out.clear();
    trim_idle(out);
    budget.shrink_to(other_capacity.saturating_add(out.capacity()));
    ok
}

/// Test probe: the listener key of every connection whose pipelined command
/// has its reply ready, pushed once per command as its task ends.
#[cfg(test)]
pub(crate) static REPLY_READY: parking_lot::Mutex<Vec<Arc<str>>> =
    parking_lot::Mutex::new(Vec::new());

/// A reply that owns what it answers with: the frame, whose payloads carry
/// their own credit, and the credit of its containers. Dropped frame first,
/// so the containers' credit outlives them.
#[derive(Debug)]
pub(crate) struct Reply {
    pub(crate) frame: Frame,
    #[expect(dead_code, reason = "held for its drop, after the frame's")]
    pub(crate) overhead: Option<crate::memory::MemoryReservation>,
}

/// What a pipelined command answers: a frame written as every reply is, or
/// a reply holding payloads, written by [`flush_answer`].
#[derive(Debug)]
pub(crate) enum Answered {
    Plain(Frame),
    Payload(Reply),
}

impl From<Frame> for Answered {
    fn from(frame: Frame) -> Self {
        Self::Plain(frame)
    }
}

impl Answered {
    /// The frame alone, for a caller that writes it itself: the payloads
    /// keep their own credit, the containers' is given back here. An
    /// adapter, not the socket route: its one caller is [`skeg_vsearch`],
    /// which serves `run_command`'s VSEARCH arm - never reached from a
    /// connection, where VSEARCH is pipelined ([`is_pipelineable`]) and
    /// written by [`flush_answer`] - and this module's tests.
    pub(crate) fn into_frame(self) -> Frame {
        match self {
            Self::Plain(frame) => frame,
            Self::Payload(reply) => reply.frame,
        }
    }
}

/// An id's decimal text in a reply, at most: a `u64` and its allocation.
const FRAME_ID_TEXT: u64 = 32;

/// The error a refused payload reply is answered with is written into the
/// connection's idle buffer, whose room its floor already holds: never more
/// than this.
const REFUSED_REPLY_MAX: usize = 1024;

/// Write `reply` and drop it: [`flush_reply`] for a reply that holds
/// payloads.
///
/// The encoding is admitted on the connection's budget before the buffer
/// that holds it exists: a fresh buffer of exactly [`frame_bound`] bytes,
/// which bounds what `encode_frame` writes, so it never grows and nothing is
/// reallocated - the peak is the payloads (their own credit), the idle `out`
/// (the floor) and this buffer (this charge). Freed, and the charge given
/// back, once the write is over, written or failed.
///
/// A read committed nothing, so a reply whose encoding the class cannot
/// cover is refused: the reply is dropped - payloads and credit with it -
/// and an error is written in its place into the idle `out`, within its
/// capacity and so within the floor. If even that does not fit, nothing is
/// written and the connection ends. Never a partial frame, never a byte the
/// budget did not cover.
async fn flush_answer(
    stream: &mut (impl tokio::io::AsyncWrite + Unpin),
    out: &mut BytesMut,
    reply: Reply,
    version: skeg_resp3::ProtoVersion,
    budget: &mut ConnectionBudget,
    other_capacity: usize,
) -> bool {
    let admitted = frame_bound(&reply.frame).and_then(|bound| {
        let want = other_capacity
            .checked_add(out.capacity())?
            .checked_add(bound)?;
        Some(budget.grow_to(want).map(|()| bound))
    });
    match admitted {
        Some(Ok(bound)) => {
            let mut encoded = BytesMut::with_capacity(bound);
            let reserved = encoded.capacity();
            encode_frame(&reply.frame, version, &mut encoded);
            debug_assert_eq!(
                encoded.capacity(),
                reserved,
                "the encoding outgrew its bound"
            );
            let ok = stream.write_all(&encoded).await.is_ok();
            drop(encoded);
            drop(reply);
            budget.shrink_to(other_capacity.saturating_add(out.capacity()));
            ok
        }
        refused => {
            drop(reply);
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedGrowth);
            let why = match refused {
                Some(Err(e)) => crate::admission::AdmissionError::from(e).wire_message(),
                _ => "ERR a reply larger than this server can count".to_owned(),
            };
            let error = Frame::Error(why.chars().take(REFUSED_REPLY_MAX / 2).collect());
            if frame_bound(&error).is_none_or(|b| b > out.capacity().min(REFUSED_REPLY_MAX)) {
                return false;
            }
            out.clear();
            encode_frame(&error, version, out);
            let ok = stream.write_all(out).await.is_ok();
            out.clear();
            ok
        }
    }
}

/// Per-connection driver. Loops until EOF / write error / fatal parse error.
///
/// `budget` is this connection's share of the ingress class, taken at accept
/// and held for the whole life of the connection. `fp_key` is the listener's
/// port, which is what an ingress failpoint is keyed on.
pub async fn handle_connection_resp3(
    mut stream: TcpStream,
    shards: ShardSet,
    tenant_backend: Option<Arc<dyn TenantBackend>>,
    budget: ConnectionBudget,
    fp_key: Arc<str>,
    admin_channel: crate::AdminChannel,
) {
    let mut budget = HeldForWork::new(budget);
    let peer = stream.peer_addr().ok();
    debug!(?peer, "RESP3 connection accepted");

    let id = CONN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut state = ConnectionState::new(id);
    let mut tenant = TenantId::ZERO;
    // Set by one thing only: a HELLO whose AUTH the backend verified. On a
    // strict server nothing but HELLO runs before it; see `gate_before_auth`.
    let mut authenticated = false;
    let mut decoder = FrameDecoder::new();
    let mut out = BytesMut::with_capacity(4096);
    // At shutdown nothing new is started: the commands already dispatched are
    // answered (the drain below the loop), the wait for the next request ends,
    // and the connection closes. A frame received but not dispatched was not
    // run.
    let mut closing = crate::auth_admission::server_closing();

    // Pipelined dispatch: data-plane commands from one connection run
    // concurrently (bounded window, responses emitted in submission order) so a
    // client's pipelined VSET burst feeds the vLog group-committer concurrently
    // instead of one-blob-per-200µs-timer serially. Session-state commands
    // (HELLO/AUTH/... - see `is_pipelineable`) are a barrier: all in-flight
    // responses are flushed in order before the barrier runs serially, so the
    // request/response ordering the client sees is unchanged.
    const PIPELINE_WINDOW: usize = 128;
    // Each in-flight command carries the bytes reserved against `budget` for
    // ITS reply (0 for one with no computable pre-dispatch bound - a read,
    // whose reservation instead happens in `flush_reply`). `reply_reserved`
    // is the running sum of those, because `ConnectionBudget::grow_to` is a
    // "hold at least this much" call, not an additive one: without tracking
    // the sum here, reserving before each of several pipelined `SKEG.VMSET`s
    // would only ever charge for the LARGEST of them, and the other 127
    // slots in the window would be free to fan out unreserved fan-out
    // replies - the multiplication the per-connection ceiling exists to stop,
    // moved one level down, from connections to one connection's pipeline.
    let mut inflight: VecDeque<(tokio::task::JoinHandle<crate::shard::Held<Answered>>, u64)> =
        VecDeque::new();
    let mut reply_reserved: u64 = 0;
    // Await the oldest in-flight command, release its share of
    // `reply_reserved`, and write its response in order. Returns false on
    // write failure (caller must stop).
    macro_rules! emit_front {
        () => {{
            let mut ok = true;
            if let Some((h, reserved)) = inflight.pop_front() {
                reply_reserved = reply_reserved.saturating_sub(reserved);
                // The hold bound first, so it is dropped after the reply.
                let (_hold, resp) = match h.await {
                    Ok(done) => (Some(done.hold), done.value),
                    Err(_) => (
                        None,
                        Answered::Plain(Frame::Error("ERR internal task failure".into())),
                    ),
                };
                let held = decoder.capacity().saturating_add(reply_reserved as usize);
                ok = match resp {
                    Answered::Plain(frame) => {
                        flush_reply(
                            &mut stream,
                            &mut out,
                            &frame,
                            state.version,
                            &mut budget,
                            held,
                        )
                        .await
                    }
                    Answered::Payload(reply) => {
                        flush_answer(
                            &mut stream,
                            &mut out,
                            reply,
                            state.version,
                            &mut budget,
                            held,
                        )
                        .await
                    }
                };
            }
            ok
        }};
    }

    'conn: loop {
        if crate::auth_admission::closed(closing.as_ref()) {
            break 'conn;
        }
        match decoder.decode() {
            Ok(Some(frame)) => match gate_before_auth(
                parse_command(frame),
                authenticated,
                tenant_backend.as_deref(),
            ) {
                Ok(cmd) if is_pipelineable(&cmd) => {
                    // RESERVE BEFORE COMMIT: a bound computable from the
                    // request is reserved (summed with everything already
                    // queued ahead of it) before the command - which may be
                    // a mutation - is allowed to run at all. A refusal here
                    // never undoes work, because no work has happened yet.
                    let this_bound = reply_upper_bound(&cmd).unwrap_or(0) as u64;
                    let refused = if this_bound > 0 {
                        let want = decoder
                            .capacity()
                            .saturating_add((reply_reserved + this_bound) as usize);
                        match budget.grow_to(want) {
                            Ok(()) => {
                                reply_reserved += this_bound;
                                None
                            }
                            Err(e) => Some(e),
                        }
                    } else {
                        None
                    };
                    let handle = match refused {
                        None => {
                            let (sh, be, t) = (shards.clone(), tenant_backend.clone(), tenant);
                            let hold = budget.token();
                            // The reply leaves the task with the hold: a
                            // cancelled connection's task drops both, the
                            // reply first.
                            #[cfg(test)]
                            let ready = Arc::clone(&fp_key);
                            let work = async move {
                                let value = crate::shard::holding(
                                    hold.clone(),
                                    exec_pipelined(cmd, t, sh, be),
                                )
                                .await;
                                #[cfg(test)]
                                REPLY_READY.lock().push(ready);
                                crate::shard::Held { value, hold }
                            };
                            (tokio::spawn(work), this_bound)
                        }
                        Some(e) => {
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::IngressRefusedGrowth,
                            );
                            let msg = crate::admission::AdmissionError::from(e).wire_message();
                            let hold = budget.token();
                            (
                                tokio::spawn(async move {
                                    crate::shard::Held {
                                        value: Answered::Plain(Frame::Error(msg)),
                                        hold,
                                    }
                                }),
                                0,
                            )
                        }
                    };
                    inflight.push_back(handle);
                    if inflight.len() >= PIPELINE_WINDOW && !emit_front!() {
                        break 'conn;
                    }
                }
                other => {
                    // Barrier (session-state command) or parse error: drain the
                    // pipeline in order, then run this one serially.
                    while !inflight.is_empty() {
                        if !emit_front!() {
                            break 'conn;
                        }
                    }
                    let response = match other {
                        Ok(cmd) => {
                            // Same reserve-before-commit as the pipelined
                            // arm above; `reply_reserved` is 0 here (the
                            // drain just above emptied it), so the bound
                            // reserved is this command's alone.
                            match reply_upper_bound(&cmd) {
                                Some(bound) if bound > 0 => {
                                    let want = decoder.capacity().saturating_add(bound);
                                    if let Err(e) = budget.grow_to(want) {
                                        skeg_telemetry::tick_counter(
                                            skeg_telemetry::Counter::IngressRefusedGrowth,
                                        );
                                        Frame::Error(
                                            crate::admission::AdmissionError::from(e)
                                                .wire_message(),
                                        )
                                    } else {
                                        // The bound above already covers this
                                        // command's reply; a KV read is not
                                        // one of them (`reply_upper_bound`
                                        // answers `None` for `GET`/`MGET`).
                                        dispatch_command(
                                            cmd,
                                            &mut state,
                                            &mut tenant,
                                            &mut authenticated,
                                            &shards,
                                            tenant_backend.as_ref(),
                                            Peer {
                                                ip: peer.map(|p| p.ip()),
                                                admin_channel,
                                            },
                                            None,
                                        )
                                        .await
                                    }
                                }
                                _ => {
                                    // Where `GET`/`MGET` land. They cannot be
                                    // sized from the request, so they carry
                                    // the budget INTO the dispatch and reserve
                                    // there, from the lengths the index holds,
                                    // before the first value is read.
                                    let held = decoder.capacity();
                                    let work = budget.token();
                                    dispatch_command(
                                        cmd,
                                        &mut state,
                                        &mut tenant,
                                        &mut authenticated,
                                        &shards,
                                        tenant_backend.as_ref(),
                                        Peer {
                                            ip: peer.map(|p| p.ip()),
                                            admin_channel,
                                        },
                                        Some(
                                            &mut ReadAdmission::new(&mut budget, held)
                                                .with_work(work),
                                        ),
                                    )
                                    .await
                                }
                            }
                        }
                        Err(refusal) => refusal.into_frame(),
                    };
                    let held = decoder.capacity();
                    if !flush_reply(
                        &mut stream,
                        &mut out,
                        &response,
                        state.version,
                        &mut budget,
                        held,
                    )
                    .await
                    {
                        break 'conn;
                    }
                }
            },
            Ok(None) => {
                // Buffer drained: emit the in-flight burst (bounds latency + lets
                // its payload writes group-commit together), then read more.
                //
                // Held only under a failpoint, and only so a test can decide
                // WHEN the pipeline drains instead of inheriting whatever the
                // kernel did with the peer's writes. Everything below already
                // accounts for `reply_reserved`, so a held pipeline keeps its
                // reservations rather than handing them back under itself.
                if !crate::fp_ingress!(IngressFailpoint::HoldPipelineDrain, &fp_key) {
                    while !inflight.is_empty() {
                        if !emit_front!() {
                            break 'conn;
                        }
                    }
                }
                // Pull a large chunk per syscall so a pipelined burst buffers
                // many frames at once (the default 4 KiB spare = one ~4 KiB VSET
                // frame, which would serialize the pipeline one-frame-per-read).
                // But only once a frame is actually mid-flight: reserving the
                // large chunk unconditionally means an idle connection - most
                // of them, under the connection semaphore's default limit -
                // pins that capacity for nothing. An idle or between-frames
                // socket gets a few KiB instead; a pipelined burst still grows
                // to the large chunk after its first partial read fills the
                // small reservation and leaves bytes buffered.
                trim_idle(decoder.buf_mut());
                // Give back what the trim released BEFORE asking for more:
                // a connection that bursted once must not still be charged for
                // its peak while it asks for the next chunk. `reply_reserved`
                // is added because `shrink_to` is a "hold at most this" call
                // and the replies still in flight are holding their own share
                // of the charge - normally zero here, since the drain above
                // just emptied the pipeline, but never negative and never a
                // reservation given back under a reply that still needs it.
                let queued = reply_reserved as usize;
                budget.shrink_to(decoder.buf_mut().capacity().saturating_add(queued));
                // The capacity the read will run in, charged BEFORE the buffer
                // is allowed to get there; the replies in flight hold the rest
                // of the allowance.
                let ceiling = read_ceiling(budget.allowance(), queued);
                let to = read_capacity(decoder.buffered(), decoder.buf_mut().capacity(), ceiling);
                let want = to.saturating_add(queued);
                if let Err(e) = crate::ingress::grow_or_stall(&mut budget, want, &fp_key).await {
                    // Back to the floor before the refusal goes out: the bytes
                    // of this frame that did arrive are not worth keeping for a
                    // frame that will not be completed, and holding them would
                    // make the refusal cost what admitting it would have.
                    *decoder.buf_mut() = BytesMut::with_capacity(4096);
                    budget.shrink_to(4096);
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedGrowth);
                    warn!(?peer, "ingress refused: {e}");
                    let err = Frame::Error(e.wire_message());
                    let _ = flush_reply(
                        &mut stream,
                        &mut out,
                        &err,
                        state.version,
                        &mut budget,
                        4096,
                    )
                    .await;
                    break 'conn;
                }
                grow_for_read(decoder.buf_mut(), to);
                let read = tokio::select! {
                    read = stream.read_buf(decoder.buf_mut()) => read,
                    () = crate::auth_admission::until_closed(&mut closing) => break 'conn,
                };
                match read {
                    Ok(0) => break,
                    Ok(_) => {
                        // Re-checked AFTER the read. `read_buf` fills the whole
                        // spare capacity, and `BytesMut::chunk_mut` will add a
                        // little more when the buffer is exactly full, so the
                        // capacity charged for a moment ago is not necessarily
                        // the capacity that came back.
                        if let Err(e) =
                            budget.grow_to(decoder.buf_mut().capacity().saturating_add(queued))
                        {
                            *decoder.buf_mut() = BytesMut::with_capacity(4096);
                            budget.shrink_to(4096);
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::IngressRefusedGrowth,
                            );
                            warn!(?peer, "ingress refused after read: {e}");
                            let err = Frame::Error(e.wire_message());
                            let _ = flush_reply(
                                &mut stream,
                                &mut out,
                                &err,
                                state.version,
                                &mut budget,
                                4096,
                            )
                            .await;
                            break 'conn;
                        }
                        // Bound per-connection buffering. A frame that never
                        // completes (protocol desync, or a bulk whose declared
                        // length is dribbled forever) would otherwise let one
                        // connection pin ~129 MiB, and N connections N× that.
                        // One max-size bulk plus headroom is the legitimate
                        // ceiling; past it the peer is misbehaving.
                        if decoder.buffered() > MAX_CONN_BUFFER {
                            warn!(?peer, "input buffer ceiling exceeded, closing");
                            break;
                        }
                        continue;
                    }
                    Err(e) => {
                        warn!(?peer, "read error: {e}");
                        break;
                    }
                }
            }
            Err(e) => {
                while !inflight.is_empty() {
                    if !emit_front!() {
                        break 'conn;
                    }
                }
                warn!(?peer, "RESP3 parse error: {e}");
                // Before authentication on a strict server the answer is the
                // same NOAUTH every frame gets, not the decoder's diagnosis:
                // the connection closes either way, and the peer learns
                // nothing about the wire it did not authenticate for.
                let err = if must_authenticate_first(authenticated, tenant_backend.as_deref()) {
                    Refusal::NoAuth.into_frame()
                } else {
                    Frame::Error(format!("ERR protocol: {e}"))
                };
                let held = decoder.capacity();
                let _ = flush_reply(
                    &mut stream,
                    &mut out,
                    &err,
                    state.version,
                    &mut budget,
                    held,
                )
                .await;
                break;
            }
        }
    }
    // Drain anything still in flight on close.
    while !inflight.is_empty() {
        if !emit_front!() {
            break;
        }
    }

    // The budget goes back HERE, and the failpoint marks that this line was
    // reached. Without it a test asserting "the class came back to zero" would
    // pass just as well on a connection that was never served at all.
    if crate::fp_ingress!(IngressFailpoint::ReleaseDeferredOnClose, &fp_key) {
        tokio::task::yield_now().await;
    }
    drop(budget);
    debug!(?peer, "RESP3 connection closed");
}

/// Coarse compute cost of a command, in `QoS` credits. A vector search's work is
/// dominated by `l_search` (the graph walk) plus `k` (the rerank), both read
/// straight from the command args with no index lookup; every other command is
/// a flat 1. Deliberately coarse: vector dimension and tenant data size are
/// roughly constant per index and can be folded in later if a measurement shows
/// the weighting is off.
fn command_cost(cmd: &Command) -> u32 {
    match cmd {
        // args: name k l_search vector [WITHPAYLOAD] [FILTER expr]
        Command::SkegVsearch { args } => {
            let num = |i: usize| {
                args.get(i)
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0)
            };
            num(1).saturating_add(num(2)).max(1)
        }
        // Each walks every key on every shard (and reclaim rewrites segments);
        // charge a flat premium so the admission gate throttles them, not the
        // per-key work which is not known from the args.
        Command::SkegSubjectErase { .. }
        | Command::SkegTenantErase { .. }
        | Command::SkegTenantDelete { .. } => 100,
        Command::SkegReclaim => 1000,
        // Policy credits, not CPU measured: a placement job walks every row
        // of an index on every shard, a consolidation one index's delta.
        Command::SkegVindexReshard { .. } | Command::SkegVindexOverlap { .. } => 1000,
        Command::SkegVindexConsolidate { .. } => 100,
        _ => 1,
    }
}

/// Classify a command for the admission gate ([`CommandKind`]). Grouped by
/// (resource, action); index-lifecycle ops stay individual (the RBAC target).
/// Exhaustive over `Command` so a new command must be classified here.
fn command_kind(cmd: &Command) -> CommandKind {
    match cmd {
        Command::Get { .. } | Command::Mget { .. } | Command::Exists { .. } => CommandKind::KvRead,
        Command::Set { .. }
        | Command::Append { .. }
        | Command::Mset { .. }
        | Command::Del { .. }
        | Command::Incr { .. }
        | Command::Decr { .. }
        | Command::IncrBy { .. }
        | Command::DecrBy { .. } => CommandKind::KvWrite,
        Command::SkegVsearch { .. } | Command::SkegVget { .. } | Command::SkegVgraph { .. } => {
            CommandKind::VectorRead
        }
        Command::SkegVset { .. } | Command::SkegVmset { .. } | Command::SkegVdel { .. } => {
            CommandKind::VectorWrite
        }
        Command::SkegVindexCreate { .. } => CommandKind::VindexCreate,
        Command::SkegVindexAlter { .. } => CommandKind::VindexAlter,
        Command::SkegVindexReshard { .. } | Command::SkegVindexOverlap { .. } => {
            CommandKind::VindexPlacement
        }
        Command::SkegVindexDrop { .. } => CommandKind::VindexDrop,
        Command::SkegVindexConsolidate { .. } => CommandKind::VindexConsolidate,
        Command::SkegVindexList | Command::SkegVindexInfo { .. } => CommandKind::VindexList,
        Command::SkegCheck { .. } => CommandKind::VindexList,
        Command::SkegVowner { .. } => CommandKind::VindexList,
        Command::SkegHealth { .. } => CommandKind::VindexList,
        Command::SkegVindexShards { .. } => CommandKind::VindexList,
        // A tenant erasing its own subject's keys is a KV write; the two
        // cross-tenant / store-wide ops are admin.
        Command::SkegSubjectErase { .. } => CommandKind::KvWrite,
        Command::SkegTenantErase { .. }
        | Command::SkegTenantDelete { .. }
        | Command::SkegReclaim
        | Command::SkegQuotaSet { .. }
        | Command::SkegQuotaGet { .. }
        | Command::SkegQosSet { .. }
        | Command::SkegQosGet { .. } => CommandKind::Admin,
        Command::Hello(_)
        | Command::Ping(_)
        | Command::Echo(_)
        | Command::Select { .. }
        | Command::SkegStats
        | Command::SkegCapabilities
        | Command::SkegShards
        | Command::SkegWhoami
        | Command::SkegAuth { .. }
        | Command::Unknown { .. } => CommandKind::Meta,
    }
}

/// Data-plane commands that read the session tenant but never mutate session
/// state, so they can be dispatched concurrently on one connection (see the
/// pipelined connection loop). Everything else - HELLO/AUTH (mutate tenant),
/// SELECT, index lifecycle, admin - is a serial barrier.
/// Why a frame did not become a command to run: it did not parse, or the
/// connection has not authenticated on a server that requires it.
enum Refusal {
    Parse(skeg_resp3::CommandError),
    NoAuth,
}

impl Refusal {
    fn into_frame(self) -> Frame {
        match self {
            Self::Parse(e) => Frame::Error(format!("ERR [SYNTAX] {e}")),
            Self::NoAuth => Frame::Error(NOAUTH_STRICT.into()),
        }
    }
}

/// The one refusal a strict server gives before authentication.
const NOAUTH_STRICT: &str = "NOAUTH authentication required (server is in strict mode)";
/// A login the connection's pre-auth deadline came before: not started, or
/// ended on the deadline or after it. The listener closes the connection.
use crate::auth_admission::PRE_AUTH_EXPIRED;

/// The pre-authentication barrier, in front of BOTH execution paths: a
/// frame is gated here, right after it parsed, before the pipelined arm
/// reserves, spawns or admits it and before the serial arm dispatches it.
/// On a server whose tenant backend is strict, a connection that has not
/// authenticated (a verified `HELLO 2|3 AUTH`: the login is accepted on
/// either protocol version, as Redis accepts it) may run nothing but a
/// `HELLO` that carries `AUTH`: every other command, `GET`, `PING` and
/// `SKEG.CAPABILITIES` included, a bare `HELLO`, a command the parser
/// refuses, and (in the connection loop, through `must_authenticate_first`)
/// a frame the decoder cannot read, answer the same `-NOAUTH`, so an
/// unauthenticated peer learns nothing about the surface, not even which
/// names exist. The gate sits after the parse and before both execution
/// paths, so a client that never says `HELLO` reaches neither.
/// `authenticated` is a state of its own, not `tenant != ZERO`: a
/// backend is free to resolve a login to any id.
fn gate_before_auth(
    parsed: Result<Command, skeg_resp3::CommandError>,
    authenticated: bool,
    backend: Option<&dyn TenantBackend>,
) -> Result<Command, Refusal> {
    if must_authenticate_first(authenticated, backend) {
        return match parsed {
            Ok(cmd @ Command::Hello(_)) if hello_carries_auth(&cmd) => Ok(cmd),
            _ => Err(Refusal::NoAuth),
        };
    }
    parsed.map_err(Refusal::Parse)
}

/// A strict backend and no verified login yet: the state in which every
/// frame but a `HELLO` carrying `AUTH` is `-NOAUTH`, the ones the decoder
/// could not read included.
fn must_authenticate_first(authenticated: bool, backend: Option<&dyn TenantBackend>) -> bool {
    !authenticated
        && backend.is_some_and(|b| matches!(b.anonymous_policy(), AnonymousPolicy::Strict))
}

fn hello_carries_auth(cmd: &Command) -> bool {
    matches!(cmd, Command::Hello(args) if args.auth.is_some())
}

fn is_pipelineable(cmd: &Command) -> bool {
    // ONLY commands whose intra-connection reordering is semantically invisible.
    // The scalar KV verbs (Get/Set/Del/Incr/... ) are DELIBERATELY excluded: two
    // pipelined ops on the same key must apply in submission order (SET a;SET b,
    // INCR atomicity, SET;GET read-after-write), but concurrent tasks reach the
    // shard mailbox in scheduler order, not submission order - so they stay serial
    // barriers. The vector write path (the batching target) is keyed by a distinct
    // id per bulk-ingest row; two writes to the SAME id in one pipeline are
    // last-write-wins (an upsert, acceptable). VSEARCH is read-only.
    matches!(
        cmd,
        Command::SkegVset { .. }
            | Command::SkegVmset { .. }
            | Command::SkegVsearch { .. }
            | Command::SkegVdel { .. }
            | Command::SkegVget { .. }
            | Command::SkegVgraph { .. }
            | Command::Ping(_)
            | Command::Echo(_)
    )
}

/// A reply this small covers `+OK`, an integer, a short array of integers,
/// or a bounded error line - which is every mutation on this wire except
/// `SKEG.VMSET` (see [`vmset_reply_upper_bound`]). Backed by
/// `every_bounded_mutations_reply_fits_the_small_bound`, which dispatches a
/// sample of each at worst-case argument sizes (the longest legal vindex
/// name, a full tenant id) and measures the encoded reply.
const SMALL_REPLY_BOUND: usize = 4096;

/// The upper bound of a `SKEG.VMSET` reply, computed from the request alone
/// (before a single item has run) by the same arithmetic `skeg_vmset` uses
/// to count items, capped at [`MAX_VMSET_ITEMS`] the same way the admission
/// check there is. One reply line per item, each at most
/// [`MAX_VMSET_ERROR_LEN`] (`skeg_vmset` caps every item's error to that via
/// `cap_item_error`), plus per-node framing.
///
/// An arity [`skeg_resp3::vmset_layout`] does not recognise still gets a
/// finite answer rather than a panic: `skeg_vmset` itself refuses that
/// request with a short error frame, which fits comfortably under any bound
/// this returns.
fn vmset_reply_upper_bound(args: &[Bytes]) -> usize {
    let n_items = skeg_resp3::vmset_layout(args)
        .map_or(0, |(first, width)| (args.len() - first) / width)
        .min(MAX_VMSET_ITEMS);
    n_items
        .saturating_mul(MAX_VMSET_ERROR_LEN.saturating_add(FRAME_NODE_OVERHEAD))
        .saturating_add(FRAME_NODE_OVERHEAD)
}

/// The largest vector `SKEG.VGET` may ever answer with, in bytes of
/// little-endian `f32`.
///
/// The honest bound is the INDEX'S OWN dim, but nothing in `ShardSet` reads
/// it synchronously today without an async fan-out (`vindex_list`) or a
/// router that only exists once an index has been trained
/// (`ShardSet::router`) - neither is a per-request-shape bound, and adding a
/// synchronous dim registry touches vindex create/drop/reopen in `shard.rs`,
/// a change bigger than the bound itself. So this is a documented constant:
/// 1 MiB is `262_144` `f32`s, an order of magnitude past any
/// embedding dimension in production use, and the same shape of ceiling
/// `MAX_VGET_VECTOR_BYTES` names so nobody has to rediscover the number.
pub(crate) const MAX_VGET_VECTOR_BYTES: usize = 1024 * 1024;

pub(crate) fn vget_reply_upper_bound() -> usize {
    MAX_VGET_VECTOR_BYTES.saturating_add(FRAME_NODE_OVERHEAD)
}

/// `SKEG.VGET ... WITHPAYLOAD`: the vector's bound, a payload at its staged
/// ceiling, a 20-digit version, a 32-digit incarnation and the array's four
/// nodes and its own.
pub(crate) fn vget_row_reply_upper_bound() -> usize {
    vget_reply_upper_bound()
        .saturating_add(MAX_PAYLOAD_BYTES)
        .saturating_add(20)
        .saturating_add(32)
        .saturating_add(4 * FRAME_NODE_OVERHEAD)
}

/// The upper bound of a `SKEG.VSEARCH` reply, computed from the request
/// alone: `k` hits (clamped to [`crate::shard::MAX_VSEARCH_K`] the same way
/// the shard clamps it), each an id (a `u64` printed as decimal, at most 20
/// digits), a score, and - only when `WITHPAYLOAD` is present - one payload
/// blob at its staged ceiling ([`MAX_PAYLOAD_BYTES`], enforced at
/// `SKEG.VSET`/`SKEG.VMSET` staging so this bound is never a guess about
/// what a write was allowed to store). `skeg_vsearch` builds exactly this
/// shape per hit: `(id, score[, payload])`.
///
/// An arity or `k` this cannot parse still gets a finite, conservative
/// answer (`k` defaults to the maximum) rather than a panic: `skeg_vsearch`
/// itself refuses a malformed request with a short error frame, which fits
/// under any bound this returns.
fn vsearch_reply_upper_bound(args: &[Bytes]) -> usize {
    let k = args
        .get(1)
        .and_then(|b| std::str::from_utf8(b).ok())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(crate::shard::MAX_VSEARCH_K)
        .min(crate::shard::MAX_VSEARCH_K);
    let with_payload = args
        .get(4..)
        .is_some_and(|tail| tail.iter().any(|a| a.eq_ignore_ascii_case(b"WITHPAYLOAD")));
    let per_hit = 20usize // id, decimal u64
        .saturating_add(FRAME_NODE_OVERHEAD)
        .saturating_add(FRAME_NODE_OVERHEAD) // score
        .saturating_add(if with_payload {
            MAX_PAYLOAD_BYTES.saturating_add(FRAME_NODE_OVERHEAD)
        } else {
            0
        });
    k.saturating_mul(per_hit)
        .saturating_add(FRAME_NODE_OVERHEAD)
}

/// The largest out-degree a Vamana graph node in this engine can carry.
///
/// Mirrors `skeg_vector::vamana::MAX_R` (currently 64), which is private to
/// that crate and not re-exported - reaching it would mean widening
/// `skeg-vector`'s public API for one constant, a change bigger than the
/// bound it would tighten. Documented here instead, the same
/// documented-constant fallback `MAX_VGET_VECTOR_BYTES` already uses: if
/// `MAX_R` ever changes, this drifts silently rather than failing to
/// compile, which is the trade a private upstream constant forces.
const VGRAPH_MAX_OUT_DEGREE: usize = 64;

/// One `SKEG.VGRAPH` node line (`n <id> <degree>\n`) or edge line
/// (`e <a> <b>\n`), generous: a `u64` printed in decimal is at most 20
/// digits, and neither line carries more than two of them.
const VGRAPH_LINE_BYTES: usize = 48;

/// The upper bound of a `SKEG.VGRAPH` reply, computed from the request
/// alone: `skeg_vgraph` clamps `count` to `[1, 2048]` before it ever reaches
/// `shards.graph_sample`, and samples at most `count` nodes, each
/// contributing at most one node line and [`VGRAPH_MAX_OUT_DEGREE`] edge
/// lines (a Vamana node's out-degree is capped at build time, never
/// exceeded at read time). `SkegVgraph` is pipelineable
/// (`is_pipelineable`), so - same as `SkegVsearch` - this is what keeps a
/// burst of them from sitting in `inflight` fully built and uncharged: a
/// typical degree (~64) at `count=2048` is on the order of several MiB per
/// reply, and `PIPELINE_WINDOW` (128) of those uncharged is the same
/// hundreds-of-MiB shape a pipeline of `SKEG.VMSET` replies has.
///
/// An unparseable `count` (or none at all - `skeg_vgraph` defaults it to
/// 120) still gets a finite, conservative answer: the clamp's own
/// ceiling, 2048.
fn vgraph_reply_upper_bound(args: &[Bytes]) -> usize {
    let count = args
        .get(1)
        .and_then(|b| std::str::from_utf8(b).ok())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2048)
        .clamp(1, 2048);
    count
        .saturating_mul(VGRAPH_LINE_BYTES)
        .saturating_add(
            count
                .saturating_mul(VGRAPH_MAX_OUT_DEGREE)
                .saturating_mul(VGRAPH_LINE_BYTES),
        )
        .saturating_add(FRAME_NODE_OVERHEAD)
}

/// The upper bound of `cmd`'s reply, computable from the REQUEST alone -
/// before the command has run, before `shards.*` is ever called. Reserving
/// this BEFORE dispatch is the rule: the allocation must
/// not precede the budget, for a read every bit as much as a mutation. A
/// mutation's own reservation additionally has to precede its COMMIT
/// (refusing after the write already happened would tell a client to retry
/// work that is done) - that is a stronger requirement a mutation carries on
/// top of this one, not a different reason for reads to skip it.
///
/// `None` means the worst case cannot be sized from the request alone - it
/// depends on how much the STORE holds (an index count, a shard count, a
/// graph sample's edges) rather than on a number the client supplied (a `k`,
/// a `WITHPAYLOAD` flag, a key count). For those, and ONLY those, the
/// allocation genuinely cannot be reserved for before it happens on this
/// server, and the bound instead falls to `frame_upper_bound` measuring the
/// `Frame` dispatch already built, right before `encode_frame` runs in
/// [`flush_reply`] - which bounds the SECOND allocation (the encoder's
/// buffer), not the first (the fetch), and is not a substitute for a
/// pre-dispatch reservation where one is computable.
///
/// Exhaustive over [`Command`], no `_` arm: a new variant has to say which
/// side of that line it is on rather than defaulting onto either one.
fn reply_upper_bound(cmd: &Command) -> Option<usize> {
    match cmd {
        // ---- mutations: reserved before dispatch runs, because dispatch is
        // where these commit. Everything here answers `+OK`, an integer, a
        // short array of integers, or a bounded error line, regardless of
        // the request's own size - except `SKEG.VMSET`, whose bound is a
        // request-derived formula, not a constant. ----
        Command::Set { .. }
        | Command::Append { .. }
        | Command::Del { .. }
        | Command::Mset { .. }
        | Command::Incr { .. }
        | Command::Decr { .. }
        | Command::IncrBy { .. }
        | Command::DecrBy { .. }
        | Command::SkegVindexCreate { .. }
        | Command::SkegVindexAlter { .. }
        | Command::SkegVindexDrop { .. }
        | Command::SkegVindexConsolidate { .. }
        | Command::SkegVset { .. }
        | Command::SkegVdel { .. }
        | Command::SkegVindexReshard { .. }
        | Command::SkegVindexOverlap { .. }
        | Command::SkegSubjectErase { .. }
        | Command::SkegTenantErase { .. }
        | Command::SkegTenantDelete { .. }
        | Command::SkegReclaim
        | Command::SkegQuotaSet { .. }
        | Command::SkegQosSet { .. } => Some(SMALL_REPLY_BOUND),
        Command::SkegVmset { args } => Some(vmset_reply_upper_bound(args)),

        // ---- reads whose worst-case reply IS computable from the request
        // AND that are pipelineable - which together is what makes a
        // pre-dispatch reservation both possible and necessary. The rule is
        // that no allocation precedes the budget, not that a commit needs
        // protection: a `SKEG.VSEARCH k=4096 WITHPAYLOAD` materialises
        // its hits and their payloads (id, score, up to a megabyte of blob
        // each) into a `Frame` BEFORE `frame_upper_bound` ever runs on it, so
        // measuring the frame after the fact catches the SECOND allocation
        // (`encode_frame`'s buffer) and misses the first (the fetch itself).
        // Because `SkegVget`/`SkegVsearch`/`SkegVgraph` are pipelineable
        // (`is_pipelineable`), a `Some` bound here also sums into
        // `reply_reserved` for the pipeline window: up to `PIPELINE_WINDOW`
        // completed,
        // payload-bearing reads sitting in `inflight` uncharged (measured at
        // 20,809,984 bytes under a 4 MiB class, 100 pipelined
        // `SKEG.VSEARCH k=50 WITHPAYLOAD`), and its twin for `SKEG.VGRAPH`
        // (count clamped to 2048, a typical Vamana out-degree of ~64 makes
        // one reply on the order of several MiB - the same hundreds-of-MiB
        // shape under `PIPELINE_WINDOW`, with no structural reason
        // `VGET`/`VSEARCH` should not share it). ----
        Command::SkegVget { args } if args.len() == 3 => Some(vget_row_reply_upper_bound()),
        Command::SkegVget { .. } => Some(vget_reply_upper_bound()),
        Command::SkegVsearch { args } => Some(vsearch_reply_upper_bound(args)),
        Command::SkegVgraph { args } => Some(vgraph_reply_upper_bound(args)),

        // ---- everything else commits nothing on the way to answering, is
        // NOT pipelineable (`Get`/`Mget`/`Exists` are deliberately excluded -
        // see `is_pipelineable`), or has no bound computable from the
        // request alone - in every one of those cases a pre-dispatch
        // reservation buys nothing `frame_upper_bound` does not already give
        // it, and can cost real correctness. ----
        //
        // `Get`/`Mget`: no pipeline accumulation is possible for them (never
        // pipelined, so never more than one such reply outstanding on a
        // connection at a time - not the hazard above), and the one bound
        // computable from the request alone is the wire's own ceiling on a
        // stored value (`MAX_BULK_LEN`, 64 MiB) - which, multiplied by even
        // a handful of `MGET` keys, refuses ordinary requests under any
        // realistically sized class (the RESP3 conformance case
        // `kv.mget.order.with.hole`, a four-key MGET, needs >512 MiB
        // against a ~270 MiB connection allowance). A bound this far from
        // the common case is not a safety margin, it is a different feature.
        // `frame_upper_bound` already reserves their real, fetched size
        // before `encode_frame` runs, and no
        // accumulation multiplies a single barrier-path GET's cost.
        //
        // `Exists`'s reply is a bare integer regardless of key count.
        // `Hello`/`Select`/`SkegAuth`/`SkegWhoami`/the quota-and-QoS
        // getters/`Unknown`/`Ping`/`Echo` are small but do not need a
        // SEPARATE reservation on top of what they already hold - adding one
        // pushed an idle connection sitting exactly at its floor a few bytes
        // over it, which a genuinely saturated class then refused, and
        // starving an existing connection on a class that is full is the one
        // thing admission must not do.
        //
        // `SkegStats`/`SkegShards`/`SkegVindexList`/`SkegCheck`/`SkegVowner`/
        // `SkegHealth`/`SkegVindexShards` are sized by how much the STORE
        // holds (index count, shard count), not by anything in the request -
        // found-not-fixed by this pass, lower severity than `VGET`/
        // `VSEARCH`/`VGRAPH` because none of them scale with an
        // attacker-chosen per-request multiplier the way `k`/`count` or a
        // payload blob does, AND none of them is pipelineable
        // (`is_pipelineable`) - so, like `Get`/`Mget`, no accumulation
        // multiplies a single reply's cost. Their bound is instead measured,
        // exactly, from the `Frame` dispatch built - see `frame_upper_bound`
        // in `flush_reply`. ----
        Command::Get { .. }
        | Command::Mget { .. }
        | Command::Hello(_)
        | Command::Select { .. }
        | Command::SkegWhoami
        | Command::SkegAuth { .. }
        | Command::SkegQuotaGet { .. }
        | Command::SkegQosGet { .. }
        | Command::Unknown { .. }
        | Command::Ping(_)
        | Command::Echo(_)
        | Command::Exists { .. }
        | Command::SkegStats
        | Command::SkegCapabilities
        | Command::SkegShards
        | Command::SkegVindexList
        | Command::SkegVindexInfo { .. }
        | Command::SkegCheck { .. }
        | Command::SkegVowner { .. }
        | Command::SkegHealth { .. }
        | Command::SkegVindexShards { .. } => None,
    }
}

/// The accepted socket's address and the server's admin channel: what the
/// operator is decided from when there is no backend.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Peer {
    pub(crate) ip: Option<IpAddr>,
    pub(crate) admin_channel: crate::AdminChannel,
}

#[cfg(test)]
impl Peer {
    /// No address, no channel: never the operator without a backend.
    pub(crate) const UNKNOWN: Self = Self {
        ip: None,
        admin_channel: crate::AdminChannel::None,
    };
}

/// Whether the caller is the operator of the store-wide commands: a backend's
/// verified admin, or - with no backend - a loopback peer of a server that
/// opted into that channel. Nothing the command carries takes part.
fn is_operator(
    tenant: TenantId,
    authenticated: bool,
    backend: Option<&Arc<dyn TenantBackend>>,
    peer: Peer,
) -> bool {
    let (known, loopback) = crate::admin_channel::peer_facts(peer.ip);
    crate::admin_channel::operator_granted(
        backend.is_some(),
        authenticated,
        backend.is_some_and(|b| b.is_admin(tenant)),
        peer.admin_channel == crate::AdminChannel::Loopback,
        known,
        loopback,
    )
}

/// Run one pipelineable command with owned inputs so it can be driven
/// concurrently with its neighbours. Admission gate + the command's handler;
/// same behaviour as the matching `dispatch_command` arm, minus the `&mut`
/// session borrow. Only ever called for [`is_pipelineable`] commands.
async fn exec_pipelined(
    cmd: Command,
    tenant: TenantId,
    shards: ShardSet,
    backend: Option<Arc<dyn TenantBackend>>,
) -> Answered {
    let admit = match backend.as_ref() {
        None => None,
        Some(ctx) => match ctx.admit(Admission {
            tenant,
            op: command_kind(&cmd),
            cost: command_cost(&cmd),
        }) {
            Ok(guard) => Some(guard),
            Err(rejected) => {
                return Answered::Plain(Frame::Error(
                    crate::admission::AdmissionError::from_backend(rejected).wire_message(),
                ));
            }
        },
    };
    owned_by(admit, exec_admitted(cmd, tenant, shards, backend)).await
}

/// [`exec_pipelined`] once admitted.
async fn exec_admitted(
    cmd: Command,
    tenant: TenantId,
    shards: ShardSet,
    backend: Option<Arc<dyn TenantBackend>>,
) -> Answered {
    let be = backend.as_ref();
    let frame = match cmd {
        Command::SkegVset { args } => skeg_vset(&args, &shards, tenant, be).await,
        Command::SkegVmset { args } => skeg_vmset(&args, &shards, tenant, be).await,
        Command::SkegVsearch { args } => return skeg_vsearch_answer(&args, &shards, tenant).await,
        Command::SkegVdel { args } => skeg_vdel(&args, &shards, tenant).await,
        Command::SkegVget { args } => skeg_vget(&args, &shards, tenant).await,
        Command::SkegVgraph { args } => skeg_vgraph(&args, &shards, tenant).await,
        Command::SkegVindexReshard { args } => skeg_vindex_reshard(&args, &shards, tenant).await,
        Command::SkegVindexOverlap { args } => {
            skeg_vindex_overlap(&args, &shards, tenant, be).await
        }
        Command::Ping(msg) => handle_ping(msg),
        Command::Echo(msg) => handle_echo(msg),
        // Unreachable: the connection loop only routes `is_pipelineable` commands
        // here, and this match covers exactly that set.
        _ => Frame::Error("ERR command not pipelineable".into()),
    };
    Answered::Plain(frame)
}

async fn dispatch_command(
    cmd: Command,
    state: &mut ConnectionState,
    tenant: &mut TenantId,
    authenticated: &mut bool,
    shards: &ShardSet,
    tenant_backend: Option<&Arc<dyn TenantBackend>>,
    peer: Peer,
    read_admission: Option<&mut ReadAdmission<'_>>,
) -> Frame {
    // Per-command admission (multi-tenant QoS). Hello/SkegAuth establish or
    // change the tenant and are never gated. Single-tenant (no backend) skips
    // entirely. The admission is held by the command and by every shard
    // request it sends (`owned_by`), so a concurrency cap reserved in `admit`
    // bounds the command's work, not only its caller's future.
    let admit = match (&cmd, tenant_backend) {
        (Command::Hello(_) | Command::SkegAuth { .. }, _) | (_, None) => None,
        (_, Some(ctx)) => {
            let admission = Admission {
                tenant: *tenant,
                op: command_kind(&cmd),
                cost: command_cost(&cmd),
            };
            match ctx.admit(admission) {
                Ok(guard) => Some(guard),
                // Through the classification, not around it. The line the
                // client sees is unchanged - a backend writes its own,
                // complete - but it is now a refusal the engine has an
                // opinion about, which is what gives the native wire a byte
                // to send and the operator a counter when the backend's
                // message carries no code word at all.
                Err(rejected) => {
                    return Frame::Error(
                        crate::admission::AdmissionError::from_backend(rejected).wire_message(),
                    );
                }
            }
        }
    };
    owned_by(
        admit,
        run_command(
            cmd,
            state,
            tenant,
            authenticated,
            shards,
            tenant_backend,
            peer,
            read_admission,
        ),
    )
    .await
}

/// `work` with the command's admission held by it and by every shard request
/// it sends, beside the hold already in force: the tenant's admitted work
/// ends when the last of them is done - a write published, or dropped
/// unserved - not when the caller's future goes.
async fn owned_by<F: std::future::Future>(
    admit: Option<crate::tenant::AdmitGuard>,
    work: F,
) -> F::Output {
    let Some(admit) = admit else {
        return work.await;
    };
    crate::shard::holding(Arc::new(std::sync::Mutex::new(admit)), work).await
}

/// [`dispatch_command`] once admitted.
#[allow(clippy::too_many_arguments)]
async fn run_command(
    cmd: Command,
    state: &mut ConnectionState,
    tenant: &mut TenantId,
    authenticated: &mut bool,
    shards: &ShardSet,
    tenant_backend: Option<&Arc<dyn TenantBackend>>,
    peer: Peer,
    read_admission: Option<&mut ReadAdmission<'_>>,
) -> Frame {
    let peer_ip = peer.ip;
    let caller = Caller {
        tenant: *tenant,
        verified: *authenticated,
    };
    match cmd {
        Command::Hello(args) => {
            // Verify credentials when AUTH is supplied. When AUTH is
            // absent and the backend asks for `Strict`, reject the
            // connection with -NOAUTH (RESP3 standard error).
            if let Some(ctx) = tenant_backend {
                match args.auth.as_ref() {
                    Some((user, pass)) => {
                        // Block a source IP that has burst past AUTH_FAIL_MAX in
                        // the window before paying the Argon2 verify cost, so a
                        // reconnect flood cannot burn CPU. Still tarpit the reply.
                        if peer_ip.is_some_and(auth_is_blocked) {
                            tokio::time::sleep(AUTH_FAIL_PENALTY).await;
                            return Frame::Error(
                                "WRONGPASS too many failed attempts, try again later".into(),
                            );
                        }
                        // Past the connection's pre-auth deadline no new
                        // verification starts, and one that ends on it or
                        // after does not sign the connection in. The deadline
                        // ends with the first sign-in: a later login is the
                        // session's, under no deadline.
                        let pre_auth =
                            crate::auth_admission::current_pre_auth().filter(|p| !p.signed_in());
                        if pre_auth
                            .as_ref()
                            .is_some_and(|p| !p.in_time(tokio::time::Instant::now()))
                        {
                            return Frame::Error(PRE_AUTH_EXPIRED.into());
                        }
                        let verified = crate::auth_admission::verify(
                            Arc::clone(ctx),
                            Arc::clone(shards.memory()),
                            user.to_owned(),
                            pass.as_bytes().to_vec(),
                            peer_ip,
                            pre_auth.as_ref().map(|p| p.deadline()),
                        )
                        .await;
                        match verified {
                            Err(message) => return Frame::Error(message.into()),
                            Ok((Some(_), at))
                                if pre_auth.as_ref().is_some_and(|p| !p.in_time(at)) =>
                            {
                                return Frame::Error(PRE_AUTH_EXPIRED.into());
                            }
                            Ok((Some(tid), _)) => {
                                if let Some(ip) = peer_ip {
                                    auth_clear(ip);
                                }
                                *tenant = tid;
                                *authenticated = true;
                                if let Some(p) = &pre_auth {
                                    p.sign_in();
                                }
                            }
                            Ok((None, _)) => {
                                // Count the failure against the source IP and
                                // tarpit the reply. HELLO/AUTH bypass the QoS
                                // gate, so this is the only online-guessing
                                // throttle.
                                if let Some(ip) = peer_ip {
                                    auth_record_failure(ip);
                                }
                                tokio::time::sleep(AUTH_FAIL_PENALTY).await;
                                return Frame::Error(
                                    "WRONGPASS invalid username-password pair".into(),
                                );
                            }
                        }
                    }
                    None => {
                        // A bare HELLO on a strict server: refused before
                        // authentication (the gate already did, this is the
                        // belt); after it, the session and its tenant stay,
                        // so a client can still switch protocol version.
                        if !*authenticated
                            && matches!(ctx.anonymous_policy(), AnonymousPolicy::Strict)
                        {
                            return Frame::Error(NOAUTH_STRICT.into());
                        }
                    }
                }
            } else if args.auth.is_some() {
                // No backend verifies credentials: an AUTH accepted here would
                // mean nothing was checked. Refused before the HELLO applies,
                // so the session is as it was.
                return Frame::Error(
                    "ERR HELLO AUTH is not available on a server started without --tenant-auth"
                        .into(),
                );
            }
            state.apply_hello_with(
                &args,
                SKEG_VERSION,
                Some(server_capabilities(
                    shards,
                    tenant_backend.map(|b| &**b),
                    *tenant,
                )),
            )
        }
        Command::Ping(msg) => handle_ping(msg),
        Command::Echo(msg) => handle_echo(msg),
        Command::Get { key } => {
            kv_get(std::slice::from_ref(&key), shards, *tenant, read_admission).await
        }
        Command::Set { key, value } => kv_set(&[key, value], shards, *tenant, tenant_backend).await,
        Command::Append { key, value } => {
            kv_append(&[key, value], shards, *tenant, tenant_backend).await
        }
        Command::Del { keys } => kv_del(&keys, shards, *tenant).await,
        Command::Exists { keys } => kv_exists(&keys, shards, *tenant).await,
        Command::Mget { keys } => kv_mget(&keys, shards, *tenant, read_admission).await,
        Command::Mset { pairs } => {
            let args: Vec<Bytes> = pairs.into_iter().flat_map(|(k, v)| [k, v]).collect();
            kv_mset(&args, shards, *tenant, tenant_backend).await
        }
        Command::Incr { key } => kv_incr_by(std::slice::from_ref(&key), shards, 1, *tenant).await,
        Command::Decr { key } => kv_incr_by(std::slice::from_ref(&key), shards, -1, *tenant).await,
        Command::IncrBy { key, delta } => kv_incrby_apply(&key, delta, shards, *tenant).await,
        Command::DecrBy { key, delta } => {
            // DECRBY semantics: subtract delta. Negating without underflow
            // check would silently wrap on i64::MIN; reject explicitly.
            let signed = match skeg_core::counter::decrement_delta(delta) {
                Some(v) => v,
                None => return typed_err("INTEGER_OVERFLOW", "value out of range"),
            };
            kv_incrby_apply(&key, signed, shards, *tenant).await
        }
        Command::Select { db } => kv_select_db(db),
        Command::SkegStats | Command::SkegShards | Command::SkegReclaim
            if !is_operator(*tenant, *authenticated, tenant_backend, peer) =>
        {
            typed_err("DENIED", "admin privileges required")
        }
        Command::SkegStats => skeg_stats(shards).await,
        Command::SkegCapabilities => {
            server_capabilities(shards, tenant_backend.map(|b| &**b), *tenant)
        }
        Command::SkegShards => skeg_shards(shards).await,
        Command::SkegWhoami => skeg_whoami(*tenant, tenant_backend.is_some()),
        Command::SkegAuth { args } => skeg_auth(&args),
        Command::SkegVindexList => skeg_vindex_list(shards, *tenant).await,
        Command::SkegVindexInfo { name } => skeg_vindex_info(&name, shards, *tenant).await,
        Command::SkegCheck { args } => skeg_check(args.as_slice(), shards, *tenant).await,
        Command::SkegVowner { args } => skeg_vowner(args.as_slice(), shards, *tenant).await,
        Command::SkegHealth { args } => skeg_health(args.as_slice(), shards, *tenant).await,
        Command::SkegVindexShards { args } => {
            skeg_vindex_shards(args.as_slice(), shards, *tenant).await
        }
        Command::SkegVindexCreate { args } => skeg_vindex_create(&args, shards, *tenant).await,
        Command::SkegVindexAlter { args } => skeg_vindex_alter(&args, shards, *tenant).await,
        Command::SkegVindexDrop { args } => skeg_vindex_drop(&args, shards, *tenant).await,
        Command::SkegVindexConsolidate { args } => {
            skeg_vindex_consolidate(&args, shards, *tenant).await
        }
        Command::SkegVset { args } => skeg_vset(&args, shards, *tenant, tenant_backend).await,
        Command::SkegVmset { args } => skeg_vmset(&args, shards, *tenant, tenant_backend).await,
        Command::SkegVdel { args } => skeg_vdel(&args, shards, *tenant).await,
        Command::SkegVget { args } => skeg_vget(&args, shards, *tenant).await,
        Command::SkegVgraph { args } => skeg_vgraph(&args, shards, *tenant).await,
        Command::SkegVindexReshard { args } => skeg_vindex_reshard(&args, shards, *tenant).await,
        Command::SkegVindexOverlap { args } => {
            skeg_vindex_overlap(&args, shards, *tenant, tenant_backend).await
        }
        Command::SkegSubjectErase { args } => skeg_subject_erase(&args, shards, *tenant).await,
        Command::SkegTenantErase { args } => {
            skeg_tenant_erase(&args, shards, caller, tenant_backend).await
        }
        // Serve mode: refused before the backend is called, whatever backend
        // is mounted - a custom one included, whose effects nobody here sees.
        Command::SkegTenantDelete { .. }
        | Command::SkegQuotaSet { .. }
        | Command::SkegQosSet { .. }
            if shards.is_read_only() =>
        {
            serve_refuses_credentials()
        }
        Command::SkegTenantDelete { args } => {
            skeg_tenant_delete(&args, shards, caller, tenant_backend).await
        }
        Command::SkegReclaim => skeg_reclaim(shards, *tenant).await,
        Command::SkegQuotaSet { args } => skeg_quota_set(&args, caller, tenant_backend),
        Command::SkegQuotaGet { args } => skeg_quota_get(&args, caller, tenant_backend),
        Command::SkegQosSet { args } => skeg_qos_set(&args, caller, tenant_backend),
        Command::SkegQosGet { args } => skeg_qos_get(&args, caller, tenant_backend),
        // Pipelined on the connection; a caller of this path writes the
        // frame itself.
        Command::SkegVsearch { args } => skeg_vsearch(&args, shards, *tenant).await,
        Command::Unknown { name, .. } => unknown_command(&name.to_ascii_uppercase()),
    }
}

/// Dispatcher for command names that did not parse into a typed
/// `Command` variant. Every KV / `SKEG.*` verb skeg supports flows
/// through the typed path; this fallback only handles
/// genuinely unknown command names and unknown `SKEG.*` verbs.
fn unknown_command(name: &str) -> Frame {
    typed_err("UNKNOWN_COMMAND", &format!("unknown command '{name}'"))
}

/// Parse a bulk-string argument as raw little-endian `f32` bytes.
fn parse_vector(b: &Bytes) -> Result<Vec<f32>, &'static str> {
    if b.len() % 4 != 0 {
        return Err("vector byte length must be a multiple of 4 (f32 LE)");
    }
    let mut out = Vec::with_capacity(b.len() / 4);
    for chunk in b.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn parse_utf8_arg<'a>(b: &'a Bytes, label: &str) -> Result<&'a str, Frame> {
    std::str::from_utf8(b).map_err(|_| Frame::Error(format!("ERR {label} must be UTF-8")))
}

fn parse_u32_arg(b: &Bytes, label: &str) -> Result<u32, Frame> {
    parse_utf8_arg(b, label)?
        .parse()
        .map_err(|_| Frame::Error(format!("ERR {label} must be a non-negative u32")))
}

fn parse_u64_arg(b: &Bytes, label: &str) -> Result<u64, Frame> {
    parse_utf8_arg(b, label)?
        .parse()
        .map_err(|_| Frame::Error(format!("ERR {label} must be a non-negative u64")))
}

fn parse_usize_arg(b: &Bytes, label: &str) -> Result<usize, Frame> {
    parse_utf8_arg(b, label)?
        .parse()
        .map_err(|_| Frame::Error(format!("ERR {label} must be a non-negative integer")))
}

/// Accepts either the wire byte as a digit ("0".."5") or its display name
/// ("f32", "tq2", ...). Byte values come from [`QuantKind::from_wire`], the
/// single source of truth for the persisted-registry / RESP3-wire encoding.
fn parse_kind_arg(b: &Bytes) -> Result<u8, Frame> {
    let s = parse_utf8_arg(b, "kind")?;
    let s = s.to_ascii_lowercase();
    if let Ok(byte) = s.parse::<u8>()
        && QuantKind::from_wire(byte).is_some()
    {
        return Ok(byte);
    }
    for (byte, kind) in QuantKind::wire_kinds() {
        if kind.wire_name() == Some(s.as_str()) {
            return Ok(*byte);
        }
    }
    Err(Frame::Error(format!(
        "ERR unknown kind '{s}'; expected f32 | int8 | binary | tq1 | tq2 | tq4"
    )))
}

/// Flat (`0`) is never written to the on-disk registry
/// (`shard::registry::persist_registry_removing`), so it does not survive a
/// restart - it stays a Rust-internal backend for tests, benchmarks and
/// exact baselines, never a choice a client can make over the wire.
fn parse_backend_arg(b: &Bytes) -> Result<u8, Frame> {
    let s = parse_utf8_arg(b, "backend")?;
    match s.to_ascii_lowercase().as_str() {
        "flat" | "0" => Ok(0),
        "disk" | "1" => Ok(1),
        other => Err(Frame::Error(format!(
            "ERR unknown backend '{other}'; expected flat | disk"
        ))),
    }
}

/// `PERSISTENCE ephemeral|durable`: whether the index survives a restart,
/// which is a property of the STORAGE and not of the search algorithm the
/// backend names. The two were one field for as long as flat meant
/// "in RAM only" and disk meant "written down"; separating them is what
/// lets a flat index be either, and what stops "accept data, then
/// disappear on restart" from being something a client reaches by
/// accident rather than by saying so.
fn parse_persistence_arg(b: &Bytes) -> Result<Persistence, Frame> {
    let s = parse_utf8_arg(b, "persistence")?;
    match s.to_ascii_lowercase().as_str() {
        "ephemeral" => Ok(Persistence::Ephemeral),
        "durable" => Ok(Persistence::Durable),
        other => Err(Frame::Error(format!(
            "ERR unknown persistence '{other}'; expected ephemeral | durable"
        ))),
    }
}

/// The combinations `SKEG.VINDEX.CREATE` accepts today, and the reason for
/// each refusal - the refusals are part of the contract, not leftovers.
///
/// `backend` is the wire byte (`0` flat, `1` disk); `persistence` is
/// `None` when the request did not name one.
fn resolve_persistence(
    backend: u8,
    persistence: Option<Persistence>,
) -> Result<Persistence, Frame> {
    match (backend, persistence) {
        // Unchanged, and the only shape the positional form can express.
        (1, None | Some(Persistence::Durable)) => Ok(Persistence::Durable),
        // A disk index IS its files; there is no ephemeral variant to ask
        // for today. Refused rather than quietly treated as durable, so
        // that offering one later is an addition and not a change of
        // meaning.
        (1, Some(Persistence::Ephemeral)) => Err(Frame::Error(
            "ERR BACKEND disk PERSISTENCE ephemeral is not offered: a disk index is \
             its files. Use PERSISTENCE durable, or BACKEND flat PERSISTENCE ephemeral"
                .into(),
        )),
        (0, Some(Persistence::Ephemeral)) => Ok(Persistence::Ephemeral),
        // A flat index is never durable: refused, so that a client asking
        // for one learns it before writing rows it expects to keep.
        (0, Some(Persistence::Durable)) => Err(Frame::Error(
            "ERR BACKEND flat PERSISTENCE durable is not offered: a flat index is \
             ephemeral. Use BACKEND flat PERSISTENCE ephemeral, or BACKEND disk"
                .into(),
        )),
        // The whole point: a flat index never gets its persistence by
        // default, because the default a client would assume is the one
        // that loses data.
        (0, None) => Err(Frame::Error(
            "ERR BACKEND flat requires PERSISTENCE ephemeral: a flat index \
             does not survive a restart, and says so when it is created"
                .into(),
        )),
        _ => Err(Frame::Error("ERR unknown backend".into())),
    }
}

/// `SKEG.VINDEX.CREATE name dim kind backend`. Name is scoped per tenant.
/// Wire byte for tq2, the default tier (recall ~1.0, sub-int8 RAM). Used when
/// `SKEG.VINDEX.CREATE` is called without an explicit kind. Mirrors
/// `parse_kind_arg`'s `"tq2" => 4`.
pub(crate) const DEFAULT_KIND_TQ2: u8 = 4;

/// What a `SKEG.VINDEX.CREATE` asks for, whichever form it was written in.
struct VindexCreateSpec {
    raw_name: String,
    dim: u32,
    kind: u8,
    backend: u8,
    /// Resolved, never `None`: the request either named one or took the
    /// only default that is not a guess (see `resolve_persistence`).
    persistence: Persistence,
    /// `L`, the search list length; `None` takes the default.
    l_search: Option<u32>,
    /// The space results are scored in; cosine unless `METRIC` said
    /// otherwise.
    space: Space,
    /// The graph and the space it is built in, resolved; `None` for a flat
    /// index, which walks no graph.
    graph: Option<(GraphKind, Space)>,
    /// The table the request started from: the template it named, else the
    /// server's `index_defaults`. What no keyword set comes from here.
    base: IndexBase,
    if_not_exists: bool,
}

/// Parse either form of `SKEG.VINDEX.CREATE`:
///
/// - positional, `name dim [kind] backend`: arity tells kind from backend,
///   because they share the numeric aliases 0 and 1; the fast path, unchanged;
/// - keyword, `name dim [KIND k] BACKEND b [L n] [IFNOTEXISTS]`: pairs in any
///   order, each at most once, `BACKEND` required. Told from the positional
///   form by a known keyword in third position or by more than four
///   arguments, the same rule the command parser applies.
///
/// Every refusal names what was wrong and happens before any shard is
/// touched: an unknown keyword, a keyword given twice or without its value,
/// a value that does not parse, `L` on a flat index, `L` of zero.
fn parse_vindex_create(
    args: &[Bytes],
    settings: &IndexSettings,
) -> Result<VindexCreateSpec, Frame> {
    let keyword_at = |i: usize| {
        args.get(i).is_some_and(|a| {
            skeg_resp3::VINDEX_CREATE_KEYWORDS
                .iter()
                .any(|k| a.eq_ignore_ascii_case(k.as_bytes()))
        })
    };
    let keyword_form = args.len() > 4 || keyword_at(2);
    if args.len() < 3 {
        return Err(Frame::Error(
            "ERR wrong number of arguments for 'SKEG.VINDEX.CREATE'; want name dim [kind] backend"
                .into(),
        ));
    }
    let raw_name = parse_utf8_arg(&args[0], "name")?.to_owned();
    let dim = parse_u32_arg(&args[1], "dim")?;
    if !keyword_form {
        let (kind_arg, backend_arg) = match args.len() {
            4 => (Some(&args[2]), &args[3]),
            3 => (None, &args[2]),
            _ => {
                return Err(Frame::Error(
                    "ERR wrong number of arguments for 'SKEG.VINDEX.CREATE'; want name dim [kind] backend"
                        .into(),
                ));
            }
        };
        let base = settings
            .base(None)
            .map_err(|e| Frame::Error(format!("ERR SKEG.VINDEX.CREATE {e}")))?;
        let kind = match kind_arg {
            Some(b) => parse_kind_arg(b)?,
            None => default_kind(&base)?,
        };
        let backend = parse_backend_arg(backend_arg)?;
        // The positional form has no room for a third property, so it can
        // only ever mean the one shape that needs no declaration. A flat
        // index named here is refused pointing at the form that CAN say
        // what it wants, rather than being given a default it did not ask
        // for.
        if backend == 0 {
            return Err(Frame::Error(
                "ERR BACKEND flat needs the keyword form to declare PERSISTENCE: \
                 SKEG.VINDEX.CREATE <name> <dim> [KIND <kind>] BACKEND flat \
                 PERSISTENCE ephemeral"
                    .into(),
            ));
        }
        return Ok(VindexCreateSpec {
            raw_name,
            dim,
            kind,
            backend,
            persistence: Persistence::Durable,
            l_search: Some(base.l),
            space: base.space,
            graph: Some((base.graph, base.graph_space.unwrap_or(base.space))),
            base,
            if_not_exists: false,
        });
    }
    let (mut kind, mut backend, mut persistence, mut l_search, mut if_not_exists) =
        (None, None, None, None, false);
    let (mut space, mut graph, mut graph_space, mut template) = (None, None, None, None);
    let mut i = 2;
    while i < args.len() {
        let word = String::from_utf8_lossy(&args[i]).to_ascii_uppercase();
        let value = |what: &str| -> Result<&Bytes, Frame> {
            args.get(i + 1)
                .ok_or_else(|| Frame::Error(format!("ERR SKEG.VINDEX.CREATE {what} needs a value")))
        };
        match word.as_str() {
            "KIND" => {
                if kind.is_some() {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE KIND given twice".into(),
                    ));
                }
                kind = Some(parse_kind_arg(value("KIND")?)?);
                i += 2;
            }
            "BACKEND" => {
                if backend.is_some() {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE BACKEND given twice".into(),
                    ));
                }
                backend = Some(parse_backend_arg(value("BACKEND")?)?);
                i += 2;
            }
            "PERSISTENCE" => {
                if persistence.is_some() {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE PERSISTENCE given twice".into(),
                    ));
                }
                persistence = Some(parse_persistence_arg(value("PERSISTENCE")?)?);
                i += 2;
            }
            "L" => {
                if l_search.is_some() {
                    return Err(Frame::Error("ERR SKEG.VINDEX.CREATE L given twice".into()));
                }
                l_search = Some(parse_l_arg("CREATE", value("L")?)?);
                i += 2;
            }
            "METRIC" | "GRAPHSPACE" => {
                let slot = if word == "METRIC" {
                    &mut space
                } else {
                    &mut graph_space
                };
                if slot.is_some() {
                    return Err(Frame::Error(format!(
                        "ERR SKEG.VINDEX.CREATE {word} given twice"
                    )));
                }
                *slot = Some(parse_space_arg("CREATE", &word, value(&word)?)?);
                i += 2;
            }
            "GRAPH" => {
                if graph.is_some() {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE GRAPH given twice".into(),
                    ));
                }
                graph = Some(parse_graph_arg("CREATE", value("GRAPH")?)?);
                i += 2;
            }
            "TEMPLATE" => {
                if template.is_some() {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE TEMPLATE given twice".into(),
                    ));
                }
                template = Some(String::from_utf8_lossy(value("TEMPLATE")?).into_owned());
                i += 2;
            }
            "IFNOTEXISTS" => {
                if if_not_exists {
                    return Err(Frame::Error(
                        "ERR SKEG.VINDEX.CREATE IFNOTEXISTS given twice".into(),
                    ));
                }
                if_not_exists = true;
                i += 1;
            }
            other => {
                return Err(Frame::Error(format!(
                    "ERR SKEG.VINDEX.CREATE unknown keyword '{other}'; expected KIND, BACKEND, PERSISTENCE, L, METRIC, GRAPH, GRAPHSPACE, TEMPLATE or IFNOTEXISTS"
                )));
            }
        }
    }
    let Some(backend) = backend else {
        return Err(Frame::Error(
            "ERR SKEG.VINDEX.CREATE needs BACKEND flat|disk".into(),
        ));
    };
    let persistence = resolve_persistence(backend, persistence)?;
    if l_search.is_some() && backend == 0 {
        return Err(Frame::Error(
            "ERR SKEG.VINDEX.CREATE L applies to BACKEND disk: a flat index walks no graph".into(),
        ));
    }
    if backend == 0
        && let Some(word) = [
            (graph.is_some(), "GRAPH"),
            (graph_space.is_some(), "GRAPHSPACE"),
        ]
        .iter()
        .find_map(|(given, word)| given.then_some(*word))
    {
        return Err(Frame::Error(format!(
            "ERR SKEG.VINDEX.CREATE {word} applies to BACKEND disk: a flat index walks no graph"
        )));
    }
    let base = settings
        .base(template.as_deref())
        .map_err(|e| Frame::Error(format!("ERR SKEG.VINDEX.CREATE {e}")))?;
    // The graph is built in the index's own space unless another is named: by
    // the request, or by the table the metric too comes from.
    let graph_space = graph_space.or(if space.is_none() {
        base.graph_space
    } else {
        None
    });
    let space = space.unwrap_or(base.space);
    let graph = (backend == 1).then(|| (graph.unwrap_or(base.graph), graph_space.unwrap_or(space)));
    let l_search = (backend == 1).then(|| l_search.unwrap_or(base.l));
    let kind = match kind {
        Some(k) => k,
        None => default_kind(&base)?,
    };
    Ok(VindexCreateSpec {
        raw_name,
        dim,
        kind,
        backend,
        persistence,
        l_search,
        space,
        graph,
        base,
        if_not_exists,
    })
}

/// The `L` of `SKEG.VINDEX.<command>`.
fn parse_l_arg(command: &str, value: &Bytes) -> Result<u32, Frame> {
    let l = parse_u32_arg(value, "L")?;
    if l == 0 || l as usize > skeg_vector::MAX_L_SEARCH {
        return Err(Frame::Error(format!(
            "ERR SKEG.VINDEX.{command} L must be at least 1 and at most {}, got {l}",
            skeg_vector::MAX_L_SEARCH
        )));
    }
    Ok(l)
}

/// The space `word` (`METRIC` or `GRAPHSPACE`) of `SKEG.VINDEX.<command>`
/// names.
fn parse_space_arg(command: &str, word: &str, value: &Bytes) -> Result<Space, Frame> {
    let name = String::from_utf8_lossy(value);
    Space::from_name(&name).ok_or_else(|| {
        Frame::Error(format!(
            "ERR SKEG.VINDEX.{command} {word} '{name}' is not served by this build; served: {}",
            Space::ALL
                .iter()
                .map(|s| s.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

/// The `GRAPH` of `SKEG.VINDEX.<command>`.
fn parse_graph_arg(command: &str, value: &Bytes) -> Result<GraphKind, Frame> {
    let name = String::from_utf8_lossy(value);
    GraphKind::from_name(&name).ok_or_else(|| {
        Frame::Error(format!(
            "ERR SKEG.VINDEX.{command} GRAPH '{name}' is not served by this build; served: {}",
            GraphKind::ALL
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

/// The wire kind of the table's code.
fn default_kind(base: &IndexBase) -> Result<u8, Frame> {
    base.code.to_wire().ok_or_else(|| {
        Frame::Error(format!(
            "ERR SKEG.VINDEX.CREATE the configured code {:?} has no wire kind",
            base.code
        ))
    })
}

async fn skeg_vindex_create(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let spec = match parse_vindex_create(args, shards.index_settings()) {
        Ok(spec) => spec,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, &spec.raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // Validate before IFNOTEXISTS probes INFO: INFO can reopen an evicted
    // index, whereas an unsupported CREATE must have no such side effect.
    if let Err(e) = crate::shard::code_policy::validate_wire_create(spec.kind, spec.backend) {
        return shard_error(&e, tenant);
    }
    if let Err(e) = spec.contract().map_or(Ok(()), |c| c.supported()) {
        return Frame::Error(format!("ERR SKEG.VINDEX.CREATE {e}"));
    }
    if spec.graph.is_none()
        && let Some(code) = QuantKind::from_wire(spec.kind)
        && let Err(e) = skeg_vector::contract::flat_supported(spec.space, code)
    {
        return Frame::Error(format!("ERR SKEG.VINDEX.CREATE {e}"));
    }
    // IFNOTEXISTS: the idempotence is decided here, on the server, against
    // the index's effective configuration, because on a client it would be
    // a race between an INFO and a CREATE. Identical is a no-op; divergent
    // names the field, so the caller learns which of its assumptions the
    // existing index breaks.
    if spec.if_not_exists {
        match shards.vindex_info_scoped(&scoped).await {
            Ok(Some(existing)) => return same_or_divergent(&spec, &existing),
            Ok(None) => {}
            Err(e) => return shard_error(&e, tenant),
        }
    }
    // `scoped` came out of `scope_vindex_or_reject`, which refused the
    // separator in the raw name and then wrote the prefix itself, so this is
    // the pre-scoped door rather than the raw one.
    let created = match spec.contract() {
        Some(contract) => {
            shards
                .vindex_create_scoped_with_contract(&scoped, spec.dim, contract)
                .await
        }
        None if spec.backend == 0 => {
            shards
                .vindex_create_scoped_flat(
                    &scoped,
                    spec.dim,
                    spec.kind,
                    spec.persistence,
                    spec.space,
                )
                .await
        }
        None => {
            shards
                .vindex_create_scoped_with_l(
                    &scoped,
                    spec.dim,
                    spec.kind,
                    spec.backend,
                    spec.persistence,
                    spec.l_search,
                )
                .await
        }
    };
    match created {
        Ok(()) => Frame::ok(),
        // Two IFNOTEXISTS creates racing: the loser sees the typed refusal
        // and asks the same question the winner would have answered.
        Err(e @ crate::shard::ShardError::AlreadyExists(_)) if spec.if_not_exists => {
            match shards.vindex_info_scoped(&scoped).await {
                Ok(Some(existing)) => same_or_divergent(&spec, &existing),
                Ok(None) => shard_error(&e, tenant),
                Err(e) => shard_error(&e, tenant),
            }
        }
        Err(e) => shard_error(&e, tenant),
    }
}

impl VindexCreateSpec {
    /// The contract a disk index gets from this request; `None` for a flat
    /// index or a code with no contract.
    fn contract(&self) -> Option<IndexContract> {
        let (graph, graph_space) = self.graph?;
        let base = IndexBase {
            space: self.space,
            graph,
            graph_space: Some(graph_space),
            code: QuantKind::from_wire(self.kind)?,
            l: self.l_search.unwrap_or(self.base.l),
            ..self.base
        };
        Some(base.contract())
    }
}

/// `OK` when the existing index is what the CREATE asked for, else an error
/// naming the first field that differs, expected and found.
fn same_or_divergent(spec: &VindexCreateSpec, existing: &crate::shard::VindexInfoRow) -> Frame {
    let wanted_l = spec
        .l_search
        .unwrap_or(crate::shard::VAMANA_L_SEARCH as u32);
    let checks: [(&str, u64, u64); 5] = [
        ("dim", u64::from(spec.dim), u64::from(existing.dim)),
        ("kind", u64::from(spec.kind), u64::from(existing.kind)),
        (
            "backend",
            u64::from(spec.backend),
            u64::from(existing.backend),
        ),
        // Its own check, not one inferred from the backend. The two are
        // equivalent only while the pairings that exist are flat+ephemeral
        // and disk+durable, and a durable flat index ends that: an index
        // that does not survive a restart must not answer "same index" to a
        // caller who asked for one that does.
        (
            "persistence",
            u64::from(spec.persistence.to_wire()),
            u64::from(existing.persistence.to_wire()),
        ),
        // A flat index has no L; comparing it would refuse every flat
        // IFNOTEXISTS on a field that does not exist.
        (
            "l",
            if spec.backend == 1 {
                u64::from(wanted_l)
            } else {
                0
            },
            if existing.backend == 1 {
                u64::from(existing.l)
            } else {
                0
            },
        ),
    ];
    for (field, wanted, found) in checks {
        if wanted != found {
            let render = |v: u64| match field {
                "kind" => QuantKind::from_wire(v as u8)
                    .and_then(|k| k.wire_name())
                    .unwrap_or("?")
                    .to_owned(),
                "backend" => (if v == 0 { "flat" } else { "disk" }).to_owned(),
                "persistence" => crate::shard::Persistence::from_wire(v as u8)
                    .map_or("?", crate::shard::Persistence::wire_name)
                    .to_owned(),
                _ => v.to_string(),
            };
            return Frame::Error(format!(
                "ERR vindex '{}' exists with a different {field}: expected {}, found {}",
                spec.raw_name,
                render(wanted),
                render(found)
            ));
        }
    }
    let name = |g: Option<(GraphKind, Space)>, part: fn((GraphKind, Space)) -> &'static str| {
        g.map_or("none", part)
    };
    let named: [(&str, &str, &str); 3] = [
        ("metric", spec.space.name(), existing.metric().name()),
        (
            "graph",
            name(spec.graph, |g| g.0.name()),
            name(existing.graph(), |g| g.0.name()),
        ),
        (
            "graph space",
            name(spec.graph, |g| g.1.name()),
            name(existing.graph(), |g| g.1.name()),
        ),
    ];
    for (field, wanted, found) in named {
        if wanted != found {
            return Frame::Error(format!(
                "ERR vindex '{}' exists with a different {field}: expected {wanted}, found {found}",
                spec.raw_name
            ));
        }
    }
    if let (Some(mine), Some(theirs)) = (spec.contract(), existing.contract)
        && let Some(differs) = differing_tuning(&mine, &theirs)
    {
        return Frame::Error(format!(
            "ERR vindex '{}' exists with a different {differs}",
            spec.raw_name
        ));
    }
    Frame::ok()
}

/// The first build or rerank parameter `theirs` sets otherwise than `mine`,
/// named with both values.
fn differing_tuning(mine: &IndexContract, theirs: &IndexContract) -> Option<String> {
    [
        ("graph degree", mine.graph.degree, theirs.graph.degree),
        ("graph l_build", mine.graph.l_build, theirs.graph.l_build),
        ("rerank mult", mine.rerank.mult, theirs.rerank.mult),
        ("rerank floor", mine.rerank.floor, theirs.rerank.floor),
        (
            "rerank stop",
            mine.rerank.stop.into(),
            theirs.rerank.stop.into(),
        ),
    ]
    .into_iter()
    .find(|(_, wanted, found)| wanted != found)
    .map(|(field, wanted, found)| format!("{field}: expected {wanted}, found {found}"))
    .or_else(|| {
        let size = |c: &IndexContract| c.cache_mib.map_or("none".to_owned(), |n| n.to_string());
        (mine.cache_mib != theirs.cache_mib).then(|| {
            format!(
                "cache size: expected {}, found {}",
                size(mine),
                size(theirs)
            )
        })
    })
}

/// `SKEG.VINDEX.DROP name`. Name is scoped per tenant.
/// The tenant id as the `u128` used for vector-quota accounting (`0` for the
/// unscoped default).
fn tenant_u128(tenant: TenantId) -> u128 {
    u128::from_le_bytes(*tenant.as_bytes())
}

/// The pairs of `SKEG.VINDEX.ALTER name keyword value ...`, in any order,
/// each keyword at most once.
fn parse_vindex_alter(
    pairs: &[Bytes],
    settings: &crate::index_settings::IndexSettings,
) -> Result<ContractChange, Frame> {
    let mut change = ContractChange::default();
    for pair in pairs.chunks(2) {
        let word = String::from_utf8_lossy(&pair[0]).to_ascii_uppercase();
        let given = match word.as_str() {
            "METRIC" => change.space.is_some(),
            "GRAPH" => change.graph.is_some(),
            "GRAPHSPACE" => change.graph_space.is_some(),
            "KIND" => change.code.is_some(),
            "L" => change.l.is_some(),
            "TEMPLATE" => change.template.is_some(),
            other => {
                return Err(Frame::Error(format!(
                    "ERR SKEG.VINDEX.ALTER unknown keyword '{other}'; expected METRIC, GRAPH, GRAPHSPACE, KIND, L or TEMPLATE"
                )));
            }
        };
        if given {
            return Err(Frame::Error(format!(
                "ERR SKEG.VINDEX.ALTER {word} given twice"
            )));
        }
        let Some(value) = pair.get(1) else {
            return Err(Frame::Error(format!(
                "ERR SKEG.VINDEX.ALTER {word} needs a value"
            )));
        };
        match word.as_str() {
            "METRIC" => change.space = Some(parse_space_arg("ALTER", &word, value)?),
            "GRAPHSPACE" => change.graph_space = Some(parse_space_arg("ALTER", &word, value)?),
            "GRAPH" => change.graph = Some(parse_graph_arg("ALTER", value)?),
            "KIND" => {
                let code = QuantKind::from_wire(parse_kind_arg(value)?);
                change.code = Some(code.ok_or_else(|| {
                    Frame::Error("ERR SKEG.VINDEX.ALTER KIND is not served by this build".into())
                })?);
            }
            "TEMPLATE" => {
                let base = settings
                    .base(Some(&String::from_utf8_lossy(value)))
                    .map_err(|e| Frame::Error(format!("ERR SKEG.VINDEX.ALTER {e}")))?;
                change.template = Some(base.contract());
            }
            _ => change.l = Some(parse_l_arg("ALTER", value)?),
        }
    }
    Ok(change)
}

/// `SKEG.VINDEX.ALTER name keyword value ...`: what is not named comes from
/// the `TEMPLATE` named, and without one stays as it is, except that `METRIC`
/// takes the graph with it unless `GRAPHSPACE` is named too, as at a create.
async fn skeg_vindex_alter(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let Some((name, pairs)) = args.split_first() else {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VINDEX.ALTER'".into());
    };
    let scoped = match parse_utf8_arg(name, "name").and_then(|n| scope_vindex_or_reject(tenant, n))
    {
        Ok(s) => s,
        Err(e) => return e,
    };
    let change = match parse_vindex_alter(pairs, shards.index_settings()) {
        Ok(change) => change,
        Err(e) => return e,
    };
    match shards.vindex_alter_scoped(&scoped, change).await {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

async fn skeg_vindex_drop(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.len() != 1 {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VINDEX.DROP'".into());
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.vindex_drop(&scoped, tenant_u128(tenant)).await {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VINDEX.CONSOLIDATE name`. Fold the disk index's streaming delta into
/// its graph (a no-op for flat indices). Useful after a bulk load.
async fn skeg_vindex_consolidate(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.len() != 1 {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VINDEX.CONSOLIDATE'".into());
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.vindex_consolidate(&scoped).await {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.SUBJECT.ERASE prefix`. Erase every KV key of the calling tenant whose
/// app-key bytes start with `prefix` (a data subject within the tenant). Logical
/// delete; the value bytes leave the disk only on a later `SKEG.RECLAIM`.
/// Returns the number of keys erased.
async fn skeg_subject_erase(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.len() != 1 {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.SUBJECT.ERASE'".into());
    }
    // The anonymous tenant's keys are unscoped, so a subject prefix cannot be
    // told apart from any other key: refuse rather than risk a store-wide wipe.
    if tenant.is_zero() {
        return Frame::Error("ERR SKEG.SUBJECT.ERASE requires an authenticated tenant".into());
    }
    if args[0].is_empty() {
        return Frame::Error("ERR subject prefix must not be empty".into());
    }
    match shards
        .erase_prefix(tenant_u128(tenant), &args[0], DEFAULT_DURABILITY)
        .await
    {
        Ok(n) => Frame::Integer(n as i64),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.TENANT.ERASE tenant`. Admin only. Erase a whole named tenant: its
/// vindexes and every KV key. Returns `[vindexes_dropped, keys_erased]`.
async fn skeg_tenant_erase(
    args: &[Bytes],
    shards: &ShardSet,
    caller: Caller,
    ctx: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    let (_backend, target) = match admin_target(&args[0], caller, ctx) {
        Ok(t) => t,
        Err(e) => return e,
    };
    match shards
        .erase_tenant(tenant_u128(target), DEFAULT_DURABILITY)
        .await
    {
        Ok((vindexes, keys)) => Frame::Array(vec![
            Frame::Integer(vindexes as i64),
            Frame::Integer(keys as i64),
        ]),
        Err(e) => shard_error(&e, caller.tenant),
    }
}

/// `SKEG.TENANT.DELETE tenant`. Admin only. The full offboarding lifecycle:
/// remove the tenant's identity (logins, then limits), wait for its commands
/// already admitted, erase its data. Returns `[vindexes, keys, logins_removed]`.
///
/// The removal's rename is the revocation: from it on no command of the
/// tenant is admitted, on any connection. Commands admitted before it end
/// before the erase, or their writes would outlive it and pass to a tenant
/// created again under the name. A wait past `TENANT_DELETE_DRAIN` answers an
/// error with the tenant revoked and its data not erased.
///
/// The target is the id the name has, whether or not its logins remain, so
/// the same command again finishes whatever a failure, or a caller gone
/// mid-way, left: a removal `NOTDURABLE` or with its quota row, a wait past
/// its limit, an erase not done. On a name never used it erases nothing and
/// removes nothing. Erasure is logical (tombstones); run `SKEG.RECLAIM` to
/// reclaim the bytes.
async fn skeg_tenant_delete(
    args: &[Bytes],
    shards: &ShardSet,
    caller: Caller,
    ctx: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    tenant_delete_within(args, shards, caller, ctx, TENANT_DELETE_DRAIN).await
}

/// How long `SKEG.TENANT.DELETE` waits for the tenant's admitted commands.
const TENANT_DELETE_DRAIN: std::time::Duration = std::time::Duration::from_secs(30);

async fn tenant_delete_within(
    args: &[Bytes],
    shards: &ShardSet,
    caller: Caller,
    ctx: Option<&Arc<dyn TenantBackend>>,
    drain: std::time::Duration,
) -> Frame {
    use crate::tenant::QuotaAdminError as E;
    let (backend, target) =
        match admin_target_by(&args[0], caller, ctx, |b, name| b.tenant_id_of(name)) {
            Ok(t) => t,
            Err(e) => return e,
        };
    if target == caller.tenant {
        // Its own command, admitted, would be waited on.
        return Frame::Error("ERR an admin cannot delete its own tenant".into());
    }
    let removal = backend.remove_tenant(target);
    if let Err(e @ (E::Unsupported | E::NotSaved(_))) = &removal {
        return Frame::Error(quota_error(e, "identity removal"));
    }
    let deadline = tokio::time::Instant::now() + drain;
    loop {
        let running = backend.in_flight(target);
        if running == 0 {
            break;
        }
        #[cfg(any(test, feature = "failpoints"))]
        crate::failpoint::note_removal_waiting(Arc::as_ptr(backend) as *const () as usize);
        if tokio::time::Instant::now() >= deadline {
            return removal_reply(
                &removal,
                Err(format!(
                    "ERR tenant revoked, {running} of its commands still running after {drain:?}: data not erased, retry"
                )),
            );
        }
        // Polled; a notify on the last guard's drop if removals become frequent.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let erased = match shards
        .erase_tenant(tenant_u128(target), DEFAULT_DURABILITY)
        .await
    {
        Ok(counts) => Ok(counts),
        Err(e) => Err(match shard_error(&e, caller.tenant) {
            Frame::Error(m) => m,
            other => format!("ERR {other:?}"),
        }),
    };
    removal_reply(&removal, erased)
}

/// A removal's reply once the identity part is decided, from what came after
/// it (the wait, the erase). The identity outcome leads: a revocation not yet
/// durable, or a quota row left, is said whatever failed next.
fn removal_reply(
    removal: &Result<u64, crate::tenant::QuotaAdminError>,
    then: Result<(u64, u64), String>,
) -> Frame {
    match (removal, then) {
        (Ok(logins), Ok((vindexes, keys))) => Frame::Array(vec![
            Frame::Integer(vindexes as i64),
            Frame::Integer(keys as i64),
            Frame::Integer(*logins as i64),
        ]),
        (Ok(_), Err(later)) => Frame::Error(later),
        (Err(e), Ok(_)) => Frame::Error(format!(
            "{}; the tenant's data is erased",
            quota_error(e, "identity removal")
        )),
        (Err(e), Err(later)) => Frame::Error(format!(
            "{}; then: {}",
            quota_error(e, "identity removal"),
            later.strip_prefix("ERR ").unwrap_or(&later)
        )),
    }
}

/// `SKEG.RECLAIM`. The operator's ([`is_operator`], checked by the dispatch).
/// Physically reclaim every dead byte across the store - the durable half of
/// an erase. Store-wide (a segment interleaves all tenants), so not
/// tenant-facing. Returns bytes reclaimed.
async fn skeg_reclaim(shards: &ShardSet, caller: TenantId) -> Frame {
    match shards.reclaim().await {
        Ok(freed) => Frame::Integer(freed as i64),
        Err(e) => shard_error(&e, caller),
    }
}

/// `SKEG.VSET name id vector_bytes`. `vector_bytes` is a bulk string
/// carrying raw little-endian `f32` values; its length must be `dim * 4`.
async fn skeg_vset(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    tenant_backend: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    if args.len() != 3 && args.len() != 5 {
        return Frame::Error(
            "ERR wrong number of arguments for 'SKEG.VSET'; want name id vector [PAYLOAD blob]"
                .into(),
        );
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let id = match parse_u64_arg(&args[1], "id") {
        Ok(v) => v,
        Err(e) => return e,
    };
    let vector = match parse_vector(&args[2]) {
        Ok(v) => v,
        Err(e) => return Frame::Error(format!("ERR {e}")),
    };
    // Optional `PAYLOAD <blob>`: an opaque byte buffer stored alongside the
    // vector and returned by a WITHPAYLOAD search.
    let payload = if args.len() == 5 {
        if !args[3].eq_ignore_ascii_case(b"PAYLOAD") {
            return Frame::Error("ERR SKEG.VSET expected PAYLOAD before the blob".into());
        }
        if args[4].len() > MAX_PAYLOAD_BYTES {
            return Frame::Error(
                crate::admission::AdmissionError::RequestTooLarge {
                    what: "SKEG.VSET payload bytes",
                    limit: MAX_PAYLOAD_BYTES as u64,
                    got: args[4].len() as u64,
                }
                .wire_message(),
            );
        }
        Some(args[4].clone())
    } else {
        None
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    // Limits come from the pluggable backend; `None` (no backend / unlimited)
    // skips the corresponding enforcement entirely. `max_disk_bytes` covers
    // the payload blob the same way it already covers a KV `SET`
    // (`docs/adr-payload-transaction.md`, "Disk quota").
    let limit = tenant_backend.and_then(|b| b.limits(tenant).max_vectors);
    let disk_limit = tenant_backend.and_then(|b| b.limits(tenant).max_disk_bytes);
    match shards
        .vset_with_disk_limit(
            &scoped,
            id,
            vector,
            tenant_u128(tenant),
            limit,
            disk_limit,
            payload,
        )
        .await
    {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VMSET name (id vector payload)+`, or `name NOPAYLOAD (id vector)+` -
/// bulk insert. Items fan out
/// concurrently so the durable payload-blob writes batch in the group committer.
/// Returns the number of items inserted.
/// Items one VMSET may carry.
///
/// A RESP array may declare `MAX_AGGREGATE_LEN` (1,048,576) elements and VMSET
/// reads them as triples, so one command could carry ~349,525 items - each
/// re-parsed into a `Vec<f32>`, which at 1024 dimensions is 1.4 GB materialised
/// before anything can refuse it. The batch is built first and fanned out
/// after, so memory admission never sees it: it is upstream of the governor,
/// not something the governor forgot to check.
///
/// 4096 because it is the number this engine already thinks in (`FLUSH_ROWS`)
/// and because the batches actually in use here are 128 to 200, so the cap
/// leaves twenty times the room anyone was using. A client with more to send
/// splits it, which is what it was already doing.
const MAX_VMSET_ITEMS: usize = 4096;

/// The longest one item's error may be in a VMSET reply.
///
/// The reply carries one per item, so up to `MAX_VMSET_ITEMS` of them. 256
/// bytes is longer than every error this path produces (the longest names a
/// vindex, two dimensions and a reason) and the product is checked against
/// `MAX_CONN_BUFFER` in the tests: a reply the connection buffer cannot hold
/// kills the connection instead of telling the client which item failed.
const MAX_VMSET_ERROR_LEN: usize = 256;

/// Vector bytes one VMSET may carry, summed across its items.
///
/// The item cap alone does not bound the size: 4096 bulks of `MAX_BULK_LEN`
/// each is 2 TB on paper. The sum of the argument LENGTHS is knowable before a
/// single f32 is copied, which is the point - it bounds the copy, not the
/// frame. (The frame itself arriving at all is a parser-level question and is
/// recorded as one; it is not VMSET's to answer.)
///
/// 64 MiB: at 1024 dimensions the item cap already keeps a batch under 16 MiB,
/// so this only ever fires on dimensions far larger than anything measured -
/// which is exactly when it should.
const MAX_VMSET_BYTES: usize = 64 * 1024 * 1024;

/// The largest opaque payload blob one vector may carry: `SKEG.VSET`'s
/// optional `PAYLOAD` blob, and each `SKEG.VMSET` item's payload field.
/// Enforced at staging, before the write ever reaches a shard.
///
/// Without a ceiling here a stored payload has no bound at all, and
/// `SKEG.VSEARCH WITHPAYLOAD`'s reply bound has nothing honest to multiply
/// by `k`: what a read can answer starts at what a write may store. 1 MiB is
/// generous for an opaque blob (a chunk of source text, a small image
/// thumbnail, a JSON document) and small enough that `MAX_VSEARCH_K` hits at
/// this cap stay a bounded reply rather than an unbounded one.
const MAX_PAYLOAD_BYTES: usize = 1024 * 1024;

async fn skeg_vmset(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    tenant_backend: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    let Some((first, width)) = skeg_resp3::vmset_layout(args) else {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VMSET'".into());
    };
    let fields = &args[first..];
    // Counted BEFORE the items are walked. Checking after would mean the
    // allocation this cap exists to prevent had already happened.
    let n_items = fields.len() / width;
    if n_items > MAX_VMSET_ITEMS {
        return Frame::Error(
            crate::admission::AdmissionError::RequestTooLarge {
                what: "SKEG.VMSET items",
                limit: MAX_VMSET_ITEMS as u64,
                got: n_items as u64,
            }
            .wire_message(),
        );
    }
    // Lengths, not contents: no copy has happened yet, and this is what stops
    // one from happening.
    let vector_bytes: usize = fields.iter().skip(1).step_by(width).map(Bytes::len).sum();
    if vector_bytes > MAX_VMSET_BYTES {
        return Frame::Error(
            crate::admission::AdmissionError::RequestTooLarge {
                what: "SKEG.VMSET vector bytes",
                limit: MAX_VMSET_BYTES as u64,
                got: vector_bytes as u64,
            }
            .wire_message(),
        );
    }
    // Same shape as the vector-bytes check above, over the third field of
    // each triple: the largest single payload, not their sum - VSEARCH
    // WITHPAYLOAD's reply bound multiplies by this per-hit ceiling, so it is
    // one blob at a time that has to stay bounded, not the batch's total.
    if width == 3
        && let Some(len) = fields.iter().skip(2).step_by(3).map(Bytes::len).max()
        && len > MAX_PAYLOAD_BYTES
    {
        return Frame::Error(
            crate::admission::AdmissionError::RequestTooLarge {
                what: "SKEG.VMSET payload bytes",
                limit: MAX_PAYLOAD_BYTES as u64,
                got: len as u64,
            }
            .wire_message(),
        );
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let mut items: Vec<(u64, Vec<f32>, Option<Bytes>)> = Vec::with_capacity(n_items);
    for item in fields.chunks_exact(width) {
        let id = match parse_u64_arg(&item[0], "id") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let vector = match parse_vector(&item[1]) {
            Ok(v) => v,
            Err(e) => return Frame::Error(format!("ERR {e}")),
        };
        let payload = item.get(2).filter(|p| !p.is_empty()).cloned();
        items.push((id, vector, payload));
    }
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let limit = tenant_backend.and_then(|b| b.limits(tenant).max_vectors);
    let disk_limit = tenant_backend.and_then(|b| b.limits(tenant).max_disk_bytes);
    let results = shards
        .vmset_with_disk_limit(&scoped, items, tenant_u128(tenant), limit, disk_limit)
        .await;
    // An array of n, one per item, in request order: `+OK` or that item's
    // error. A bare count could not name the item that failed, and a single
    // error would say nothing about the n-1 items that did not.
    Frame::Array(
        results
            .iter()
            .map(|r| match r {
                Ok(()) => Frame::ok(),
                Err(e) => match shard_error(e, tenant) {
                    Frame::Error(msg) => Frame::Error(cap_item_error(&msg)),
                    other => other,
                },
            })
            .collect(),
    )
}

/// One item's error, capped.
///
/// The reply is now n errors rather than one, so its size is the item cap
/// times this - and a reply the connection buffer cannot hold is a connection
/// that dies rather than a client that learns which item failed. Cut on a
/// character boundary: an error message can carry a vindex name, and names are
/// UTF-8.
fn cap_item_error(msg: &str) -> String {
    if msg.len() <= MAX_VMSET_ERROR_LEN {
        return msg.to_owned();
    }
    let mut end = MAX_VMSET_ERROR_LEN;
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &msg[..end])
}

/// `SKEG.VDEL name id`.
async fn skeg_vdel(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.len() != 2 {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VDEL'; want name id".into());
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let id = match parse_u64_arg(&args[1], "id") {
        Ok(v) => v,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.vdel(&scoped, id, tenant_u128(tenant)).await {
        Ok(true) => Frame::Integer(1),
        Ok(false) => Frame::Integer(0),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VGET name id`: the stored f32 vector, little-endian bytes, or Null.
/// The read twin of VSET: what went in comes back bit-exact, so a client
/// never re-embeds a document whose vector the index already holds.
async fn skeg_vget(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.len() == 3 && args[2].eq_ignore_ascii_case(b"WITHPAYLOAD") {
        return skeg_vget_row(&args[..2], shards, tenant).await;
    }
    if args.len() != 2 {
        return Frame::Error("ERR wrong number of arguments for 'SKEG.VGET'; want name id".into());
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let id = match parse_u64_arg(&args[1], "id") {
        Ok(v) => v,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.vget(&scoped, id).await {
        Ok(Some(v)) => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            Frame::Bulk(bytes.into())
        }
        Ok(None) => Frame::Null,
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VGET name id WITHPAYLOAD`: the row from one observation, always an
/// array of four:
///
/// 1. the vector, f32 little-endian bytes, or Null when no row is live;
/// 2. the payload: a bulk when one is stored (empty included), Null when
///    none is, and Null when no row is live;
/// 3. the row's version, a decimal `u64` as a bulk, Null when no row is live;
/// 4. the index's incarnation as `VINDEX.INFO` gives it, 32 hex digits, Null
///    for an index from before incarnations; answered for an absent row too.
///
/// The four come from one observation: the shard re-checks liveness,
/// version and incarnation after the payload is read and starts again if
/// any moved, answering `Busy` when it keeps moving.
async fn skeg_vget_row(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let id = match parse_u64_arg(&args[1], "id") {
        Ok(v) => v,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let row = match shards.vget_with_payload(&scoped, id).await {
        Ok(row) => row,
        Err(e) => return shard_error(&e, tenant),
    };
    let incarnation = if crate::shard::IndexGeneration::new(row.generation).is_legacy() {
        Frame::Null
    } else {
        Frame::Bulk(Bytes::from(format!("{:032x}", row.generation)))
    };
    let Some(vector) = row.vector else {
        return Frame::Array(vec![Frame::Null, Frame::Null, Frame::Null, incarnation]);
    };
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for x in vector {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    Frame::Array(vec![
        Frame::Bulk(bytes.into()),
        row.payload.map_or(Frame::Null, Frame::Bulk),
        Frame::Bulk(Bytes::from(row.version.to_string())),
        incarnation,
    ])
}

/// `SKEG.VINDEX.RESHARD name`: train the router, move every row to its
/// semantic owner. Returns the number of rows moved.
/// `SKEG.VINDEX.SHARDS <index>` - per-shard LSM state. LIST sums across
/// shards, and thresholds are written per shard: reading the sum against a
/// per-shard threshold is how a real fix aimed at the wrong number.
async fn skeg_vindex_shards(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, name) {
        Ok(s) => s,
        Err(f) => return f,
    };
    match shards.vindex_per_shard(&scoped).await {
        Ok(lines) => Frame::Bulk(Bytes::from(lines.join("\n") + "\n")),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.HEALTH <index>` - is maintenance keeping up? Separate from CHECK,
/// which certifies integrity: an index can be perfectly intact and losing
/// recall because runs are piling up faster than they merge.
async fn skeg_health(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, name) {
        Ok(s) => s,
        Err(f) => return f,
    };
    match shards.health(&scoped).await {
        Ok(lines) => Frame::Bulk(Bytes::from(lines.join("\n") + "\n")),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VOWNER <index> <id> [id...]` - the shard holding each id, as a flat
/// array of integers (replica, when one exists, follows as a second entry;
/// -1 means none). Diagnostic: lets a benchmark report the PLACEMENT its
/// numbers were taken under.
async fn skeg_vowner(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, name) {
        Ok(s) => s,
        Err(f) => return f,
    };
    let mut ids = Vec::with_capacity(args.len() - 1);
    for a in &args[1..] {
        match std::str::from_utf8(a)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
        {
            Some(v) => ids.push(v),
            None => return Frame::Error("ERR id must be an unsigned integer".into()),
        }
    }
    match shards.owners_of(&scoped, &ids).await {
        Ok(rows) => Frame::Array(
            rows.into_iter()
                .flat_map(|(p, r)| {
                    [
                        Frame::Integer(i64::from(p)),
                        Frame::Integer(r.map_or(-1, i64::from)),
                    ]
                })
                .collect(),
        ),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.CHECK <index>` - the operator's fsck. Returns one line per problem
/// found, or a single `OK` line when the index is healthy. Read-only.
async fn skeg_check(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, name) {
        Ok(s) => s,
        Err(f) => return f,
    };
    match shards.check(&scoped).await {
        Ok(problems) if problems.is_empty() => Frame::Bulk(Bytes::from("OK\n")),
        Ok(problems) => Frame::Bulk(Bytes::from(problems.join("\n") + "\n")),
        Err(e) => shard_error(&e, tenant),
    }
}

async fn skeg_vindex_reshard(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.reshard(&scoped, 0.25, 15, tenant_u128(tenant)).await {
        Ok(moved) => Frame::Integer(moved as i64),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VINDEX.OVERLAP name [tau]`: targeted boundary replication.
///
/// A replica is a second physical copy of the row's payload blob and nothing
/// deletes the first, so the tenant's `max_disk_bytes` rides in with it - the
/// only internal write that both duplicates bytes and keeps them. Replicas
/// that do not fit are skipped, not refused - see
/// `ShardSet::overlap_with_disk_limit` and `docs/adr-payload-transaction.md`,
/// "Disk quota".
async fn skeg_vindex_overlap(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    tenant_backend: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let tau = match args.get(1) {
        Some(b) => match std::str::from_utf8(b)
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            Some(v) if v > 0.0 => v,
            _ => return Frame::Error("ERR tau must be a positive number".into()),
        },
        None => 0.05,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let disk_limit = tenant_backend.and_then(|b| b.limits(tenant).max_disk_bytes);
    match shards
        .overlap_with_disk_limit(&scoped, tau, tenant_u128(tenant), disk_limit)
        .await
    {
        Ok(n) => Frame::Integer(n as i64),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `SKEG.VGRAPH name [count] [shard]`: text lines `n <id> <degree>` then
/// `e <from> <to>` - a one-hop sample of one shard's base graph, sized for a
/// force-directed view (default 120 seeds, shard 0).
async fn skeg_vgraph(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let count = match args.get(1) {
        Some(b) => match parse_u64_arg(b, "count") {
            Ok(v) => (v as usize).clamp(1, 2048),
            Err(e) => return e,
        },
        None => 120,
    };
    let shard = match args.get(2) {
        Some(b) => match parse_u64_arg(b, "shard") {
            Ok(v) => v as usize,
            Err(e) => return e,
        },
        None => 0,
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match shards.graph_sample(&scoped, shard, count).await {
        Ok((nodes, edges)) => {
            let mut body = String::new();
            for (id, deg) in nodes {
                body.push_str(&format!("n {id} {deg}\n"));
            }
            for (a, b) in edges {
                body.push_str(&format!("e {a} {b}\n"));
            }
            Frame::Bulk(Bytes::from(body))
        }
        Err(e) => shard_error(&e, tenant),
    }
}

/// Parse a quota limit field: `*` means unlimited (`None`), else a `u64`.
fn parse_quota_limit(b: &Bytes) -> Result<Option<u64>, Frame> {
    if b.as_ref() == b"*" {
        return Ok(None);
    }
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Some)
        .ok_or_else(|| {
            Frame::Error("ERR limit must be a non-negative integer or '*' for unlimited".into())
        })
}

/// Who sends a command: the connection's tenant, and whether a backend
/// verified the login that set it. An admin check reads both: a backend may
/// call any id an admin, the anonymous one of a lenient server included.
#[derive(Clone, Copy)]
struct Caller {
    tenant: TenantId,
    verified: bool,
}

#[cfg(test)]
impl Caller {
    fn signed_in(tenant: TenantId) -> Self {
        Self {
            tenant,
            verified: true,
        }
    }
}

/// Admin-command preamble: require a backend, require the caller be its
/// verified admin, then resolve the tenant-name arg to a tenant id.
fn admin_target<'a>(
    name_arg: &Bytes,
    caller: Caller,
    ctx: Option<&'a Arc<dyn TenantBackend>>,
) -> Result<(&'a Arc<dyn TenantBackend>, TenantId), Frame> {
    admin_target_by(name_arg, caller, ctx, |b, name| b.resolve_tenant(name))
}

fn admin_target_by<'a>(
    name_arg: &Bytes,
    caller: Caller,
    ctx: Option<&'a Arc<dyn TenantBackend>>,
    resolve: impl FnOnce(&dyn TenantBackend, &str) -> Option<TenantId>,
) -> Result<(&'a Arc<dyn TenantBackend>, TenantId), Frame> {
    let Some(backend) = ctx else {
        return Err(Frame::Error(
            "ERR multi-tenant backend not configured".into(),
        ));
    };
    if !(caller.verified && backend.is_admin(caller.tenant)) {
        return Err(typed_err("DENIED", "admin privileges required"));
    }
    let name = parse_utf8_arg(name_arg, "tenant")?;
    resolve(backend.as_ref(), name)
        .map(|target| (backend, target))
        .ok_or_else(|| Frame::Error("ERR unknown tenant".into()))
}

/// A credentials or quota mutation in serve mode.
fn serve_refuses_credentials() -> Frame {
    Frame::Error(
        "ERR server is in serve mode (read-only): credentials and quotas are not changed"
            .to_owned(),
    )
}

/// `SKEG.QUOTA.SET tenant max_vectors max_disk_bytes`. Admin only: sets a
/// target tenant's hard quotas. Each limit is a `u64` or `*` (unlimited).
fn skeg_quota_set(args: &[Bytes], caller: Caller, ctx: Option<&Arc<dyn TenantBackend>>) -> Frame {
    let (backend, target) = match admin_target(&args[0], caller, ctx) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let max_vectors = match parse_quota_limit(&args[1]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let max_disk_bytes = match parse_quota_limit(&args[2]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let limits = crate::quota::TenantLimits {
        max_vectors,
        max_disk_bytes,
    };
    match backend.set_limits(target, limits) {
        Ok(()) => Frame::ok(),
        Err(e) => Frame::Error(quota_error(&e, "setting quotas")),
    }
}

/// The reply to a credentials or quota write that did not complete: what it
/// left in force, so a client never reads "nothing changed" for a change
/// already applied.
fn quota_error(e: &crate::tenant::QuotaAdminError, what: &str) -> String {
    use crate::tenant::QuotaAdminError as E;
    match e {
        E::Unsupported => format!("ERR backend does not support {what}"),
        E::NotSaved(why) => format!("ERR {what} failed, nothing changed: {why}"),
        E::NotDurable(why) => {
            format!("NOTDURABLE {what} applied but not yet durable, retry to make it so: {why}")
        }
        E::LimitsLeft { why, durable: true } => {
            format!("ERR logins removed, quota row left, retry to remove it: {why}")
        }
        E::LimitsLeft {
            why,
            durable: false,
        } => {
            format!(
                "NOTDURABLE logins removed but not yet durable, quota row left, retry to finish: {why}"
            )
        }
    }
}

/// `SKEG.QUOTA.GET tenant`. Admin only: returns `[max_vectors, max_disk_bytes]`
/// as bulk strings, with `*` for an unlimited field.
fn skeg_quota_get(args: &[Bytes], caller: Caller, ctx: Option<&Arc<dyn TenantBackend>>) -> Frame {
    let (backend, target) = match admin_target(&args[0], caller, ctx) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let limits = backend.limits(target);
    let fmt = |o: Option<u64>| o.map_or_else(|| "*".to_string(), |v| v.to_string());
    Frame::Array(vec![
        Frame::Bulk(Bytes::from(fmt(limits.max_vectors))),
        Frame::Bulk(Bytes::from(fmt(limits.max_disk_bytes))),
    ])
}

/// `SKEG.QOS.SET tenant qps burst max_concurrent`. Admin only: sets a target
/// tenant's `QoS` limits. Each field is a `u32` or `*` (unlimited).
fn skeg_qos_set(args: &[Bytes], caller: Caller, ctx: Option<&Arc<dyn TenantBackend>>) -> Frame {
    let (backend, target) = match admin_target(&args[0], caller, ctx) {
        Ok(t) => t,
        Err(e) => return e,
    };
    if !backend.supports_qos() {
        return qos_unsupported();
    }
    let rate = match parse_qos_limit(&args[1]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let burst = match parse_qos_limit(&args[2]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let max_concurrent = match parse_qos_limit(&args[3]) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let qos = crate::quota::TenantQos {
        rate,
        burst,
        max_concurrent,
    };
    match backend.set_qos(target, qos) {
        Ok(()) => Frame::ok(),
        Err(e) => Frame::Error(quota_error(&e, "setting qos")),
    }
}

/// `SKEG.QOS.GET tenant`. Admin only: returns `[qps, burst, max_concurrent]` as
/// bulk strings, with `*` for an unlimited field.
fn skeg_qos_get(args: &[Bytes], caller: Caller, ctx: Option<&Arc<dyn TenantBackend>>) -> Frame {
    let (backend, target) = match admin_target(&args[0], caller, ctx) {
        Ok(t) => t,
        Err(e) => return e,
    };
    // A backend that stores no QoS answers no limits, which would read as
    // a policy of none configured.
    if !backend.supports_qos() {
        return qos_unsupported();
    }
    let qos = backend.qos(target);
    let fmt = |o: Option<u32>| o.map_or_else(|| "*".to_string(), |v| v.to_string());
    Frame::Array(vec![
        Frame::Bulk(Bytes::from(fmt(qos.rate))),
        Frame::Bulk(Bytes::from(fmt(qos.burst))),
        Frame::Bulk(Bytes::from(fmt(qos.max_concurrent))),
    ])
}

/// The answer to a `QoS` command on a backend that stores none.
fn qos_unsupported() -> Frame {
    Frame::Error("ERR qos is not supported by this server's tenant backend".into())
}

/// Parse a `QoS` limit field: `*` = unlimited (`None`), else a `u32`.
fn parse_qos_limit(b: &Bytes) -> Result<Option<u32>, Frame> {
    if b.as_ref() == b"*" {
        return Ok(None);
    }
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .map(Some)
        .ok_or_else(|| {
            Frame::Error("ERR qos limit must be a non-negative integer or '*' for unlimited".into())
        })
}

/// `SKEG.VSEARCH name k l_search vector_bytes`. Returns an array of
/// `k` pairs `[id (bulk u64-string), score (Double in RESP3 / Bulk in RESP2)]`.
#[tracing::instrument(
    name = "vsearch",
    skip(args, shards),
    fields(
        tenant = %tenant,
        vindex = tracing::field::Empty,
        k = tracing::field::Empty,
        l_search = tracing::field::Empty,
        vector_dim = tracing::field::Empty,
        hits = tracing::field::Empty,
    ),
)]
/// [`skeg_vsearch_answer`] as a frame alone, for a caller that writes it
/// itself.
async fn skeg_vsearch(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    skeg_vsearch_answer(args, shards, tenant).await.into_frame()
}

async fn skeg_vsearch_answer(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Answered {
    let started = Instant::now();
    if !(4..=8).contains(&args.len()) {
        return Answered::Plain(Frame::Error(
            "ERR wrong number of arguments for 'SKEG.VSEARCH'; want name k l_search vector \
             [WITHPAYLOAD] [FILTER expr] [EXPLAIN]"
                .into(),
        ));
    }
    let raw_name = match parse_utf8_arg(&args[0], "name") {
        Ok(s) => s,
        Err(e) => return Answered::Plain(e),
    };
    let k = match parse_usize_arg(&args[1], "k") {
        Ok(v) => v,
        Err(e) => return Answered::Plain(e),
    };
    let l_search = match parse_u32_arg(&args[2], "l_search") {
        Ok(v) => v,
        Err(e) => return Answered::Plain(e),
    };
    let query = match parse_vector(&args[3]) {
        Ok(v) => v,
        Err(e) => return Answered::Plain(Frame::Error(format!("ERR {e}"))),
    };
    // Optional tail: `WITHPAYLOAD`, `FILTER <expr>` and/or `EXPLAIN`, in
    // any order. `EXPLAIN` twice is refused here, like every other argument
    // the tail does not expect, before any shard is asked.
    let mut want_payload = false;
    let mut filter = None;
    let mut explain = false;
    let mut i = 4;
    while i < args.len() {
        if args[i].eq_ignore_ascii_case(b"WITHPAYLOAD") {
            want_payload = true;
            i += 1;
        } else if args[i].eq_ignore_ascii_case(b"EXPLAIN") {
            if explain {
                return Answered::Plain(Frame::Error(
                    "ERR SKEG.VSEARCH EXPLAIN given twice".into(),
                ));
            }
            explain = true;
            i += 1;
        } else if args[i].eq_ignore_ascii_case(b"FILTER") {
            let Some(expr) = args.get(i + 1) else {
                return Answered::Plain(Frame::Error(
                    "ERR SKEG.VSEARCH FILTER needs an expression".into(),
                ));
            };
            let expr = match parse_utf8_arg(expr, "filter") {
                Ok(s) => s,
                Err(e) => return Answered::Plain(e),
            };
            match parse_filter(expr) {
                Ok(f) => filter = Some(f),
                Err(e) => return Answered::Plain(Frame::Error(format!("ERR bad FILTER: {e}"))),
            }
            i += 2;
        } else {
            return Answered::Plain(Frame::Error(format!(
                "ERR unexpected SKEG.VSEARCH argument; want WITHPAYLOAD, FILTER or EXPLAIN, got \
                 '{}'",
                String::from_utf8_lossy(&args[i])
            )));
        }
    }
    let span = tracing::Span::current();
    span.record("vindex", raw_name);
    span.record("k", k);
    span.record("l_search", l_search);
    span.record("vector_dim", query.len());
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(e) => return Answered::Plain(e),
    };
    let searched = if explain {
        shards
            .vsearch_explain_held(
                &scoped,
                query,
                k,
                l_search,
                tenant_u128(tenant),
                want_payload,
                filter,
            )
            .await
            .map(|(answer, explained)| (answer, Some(explained)))
    } else {
        shards
            .vsearch_held(
                &scoped,
                query,
                k,
                l_search,
                tenant_u128(tenant),
                want_payload,
                filter,
            )
            .await
            .map(|answer| (answer, None))
    };
    // The answer stays whole - its hits and their containers' credit in one
    // owner - until the frame's nodes are admitted: a refusal below frees
    // the hits before their credit.
    let (mut answer, explained) = match searched {
        Ok(searched) => searched,
        Err(e) => return Answered::Plain(shard_error(&e, tenant)),
    };
    span.record("hits", answer.hits.len());
    // Default: flat [id, score, ...] pairs (unchanged). WITHPAYLOAD:
    // [id, score, payload, ...] triples, where payload is a bulk string
    // (empty blobs included) or Null when the id has no stored payload.
    let stride = if want_payload { 3 } else { 2 };
    // The frame's nodes and each id's text, on the answer's credit before
    // they exist: a payload reply is refused whole rather than built past it.
    if want_payload {
        let nodes = (answer.hits.len() as u64)
            .checked_mul(stride as u64 * std::mem::size_of::<Frame>() as u64 + FRAME_ID_TEXT)
            .and_then(|n| n.checked_add(2 * std::mem::size_of::<Frame>() as u64));
        let held = match nodes.map(|n| shards.memory().try_reserve(n)) {
            Some(Ok(held)) => held,
            Some(Err(e)) => {
                return Answered::Plain(shard_error(
                    &crate::shard::ShardError::Admission(
                        crate::admission::AdmissionError::MemoryAtRead(e),
                    ),
                    tenant,
                ));
            }
            None => {
                return Answered::Plain(shard_error(
                    &crate::shard::ShardError::Admission(
                        crate::admission::AdmissionError::MemoryAtRead(
                            crate::memory::MemoryRejected::ArithmeticOverflow {
                                requested: u64::MAX,
                            },
                        ),
                    ),
                    tenant,
                ));
            }
        };
        match answer.overhead.as_mut() {
            Some(acc) => {
                let merged = acc.merge(held);
                debug_assert!(merged.is_ok(), "a reply's credits on two governors");
            }
            None => answer.overhead = Some(held),
        }
    }
    let mut out = Vec::with_capacity(answer.hits.len() * stride);
    for (id, score, payload) in answer.hits.drain(..) {
        out.push(Frame::Bulk(Bytes::from(id.to_string())));
        out.push(Frame::Double(f64::from(score)));
        if want_payload {
            out.push(payload.map_or(Frame::Null, Frame::Bulk));
        }
    }
    let hits = Frame::Array(out);
    let frame = match explained {
        // EXPLAIN: the hits exactly as above, then the text. An
        // Array and not a Map so a client that reads hits today
        // takes element 0 and changes nothing else.
        Some(explained) => Frame::Array(vec![
            hits,
            Frame::Bulk(Bytes::from(render_explain(
                raw_name,
                l_search,
                &explained,
                started.elapsed(),
            ))),
        ]),
        None => hits,
    };
    if want_payload {
        Answered::Payload(Reply {
            frame,
            overhead: answer.overhead.take(),
        })
    } else {
        Answered::Plain(frame)
    }
}

/// The `EXPLAIN` text: a profile of the search that just ran, one block
/// per shard and a total, human-readable and declared unstable on its
/// first line. Composed here and nowhere else; the probes come from
/// [`SearchExplain`](crate::shard::SearchExplain) untouched.
///
/// A line that is absent is a phase that did not run, not a zero: a flat
/// index has no `walk` and no `rerank`, a query without `FILTER` has no
/// `filter`. Counts in the total are sums over the shards; times in the
/// total are the slowest shard's, because the shards run in parallel and a
/// sum would not be a duration anything waited for.
fn render_explain(
    name: &str,
    l_requested: u32,
    explained: &crate::shard::SearchExplain,
    wall: Duration,
) -> String {
    use crate::shard::SearchBackend;
    use skeg_vector::{EntryCache, SearchPlan};
    use std::fmt::Write;

    fn ms(ns: u64) -> String {
        format!("{:.2}ms", ns as f64 / 1_000_000.0)
    }
    fn plan_name(plan: SearchPlan) -> &'static str {
        match plan {
            SearchPlan::Walk => "walk",
            SearchPlan::ExactScan => "exact-scan",
            SearchPlan::IvfRoute => "ivf-route",
            SearchPlan::FlatScan => "flat-scan",
        }
    }
    /// The slowest shard's time for a phase, kept only once a shard ran it.
    fn slowest(slot: &mut Option<u64>, ns: u64) {
        *slot = Some(slot.unwrap_or(0).max(ns));
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "skeg explain v0 (unstable: lines, names and units may change between releases; not for \
         programs)"
    );
    let Some((_, first)) = explained.shards.first() else {
        let _ = writeln!(out, "index {name} shards 0");
        let _ = writeln!(out, "total:");
        let _ = writeln!(
            out,
            "  time merge {} wall {}",
            ms(explained.merge_ns),
            ms(wall.as_nanos() as u64)
        );
        return out;
    };
    let kind = QuantKind::from_wire(first.kind)
        .and_then(|k| k.wire_name())
        .unwrap_or("?");
    let backend = match first.backend {
        SearchBackend::Flat => "flat",
        SearchBackend::Disk => "disk",
    };
    let _ = write!(out, "index {name} kind {kind} backend {backend}");
    // Only a walk has an L, and only a shard that walked knows it: the
    // first such shard names it, and the others must agree (they share the
    // index and the request; a disagreement is worth saying out loud).
    let walked: Vec<u32> = explained
        .shards
        .iter()
        .filter_map(|(_, st)| st.l_used)
        .collect();
    if let Some(&l) = walked.first() {
        let _ = write!(out, " l {l}");
        if walked.iter().any(|&other| other != l) {
            let _ = write!(out, " (differs by shard: {walked:?})");
        } else if l_requested == 0 {
            let _ = write!(out, " (index default)");
        } else if l != l_requested {
            let _ = write!(out, " (clamped)");
        }
    }
    let _ = writeln!(out, " k {} shards {}", first.k_used, explained.shards.len());

    // Sums and maxima for the total. A phase no shard ran stays absent.
    let (mut visited, mut reads, mut cosines, mut matched, mut candidates) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut any_walk = false;
    let (
        mut t_payload_index,
        mut t_filter,
        mut t_cand,
        mut t_rerank,
        mut t_delta,
        mut t_payload,
        mut t_prepare,
    ) = (
        None::<u64>,
        None::<u64>,
        None::<u64>,
        None::<u64>,
        None::<u64>,
        None::<u64>,
        None::<u64>,
    );
    for (shard, st) in &explained.shards {
        let _ = writeln!(out, "shard {shard}:");
        match st.engine {
            None if st.filter.is_none() && st.payload_ns.is_none() => {
                // No rows, or a k of zero: the search returned before any
                // phase, and no other phase ran either.
                let _ = writeln!(out, "  nothing ran");
            }
            None => {
                // The filter ran (below) and found nothing the index holds
                // to score, or k was zero: the search phase was skipped.
                let _ = writeln!(out, "  search skipped");
            }
            Some(e) => match e.plan {
                SearchPlan::Walk => {
                    any_walk = true;
                    let cache = match e.entry_cache {
                        EntryCache::Hit => "hit",
                        EntryCache::Miss => "miss",
                        EntryCache::NotConsulted => "off",
                    };
                    let _ = writeln!(
                        out,
                        "  walk visited {} segments {} candidates {} entry_cache {cache} \
                         run_scan_fallback {}",
                        e.visited, e.segments, e.candidates, e.run_scan_fallbacks
                    );
                    let _ = writeln!(
                        out,
                        "  rerank reads {} budget {} adaptive_skips {}",
                        e.rerank_reads, e.rerank_budget, e.adaptive_skips
                    );
                }
                SearchPlan::ExactScan | SearchPlan::IvfRoute => {
                    let _ = writeln!(
                        out,
                        "  rerank reads {} budget {} adaptive_skips {}",
                        e.rerank_reads, e.rerank_budget, e.adaptive_skips
                    );
                }
                SearchPlan::FlatScan => {
                    let _ = write!(out, "  scan rows {}", e.candidates);
                    if st.filter.is_none() {
                        let _ = write!(out, " plan flat-scan");
                    }
                    let _ = writeln!(out);
                    // The quantized flat paths re-rank their survivors with
                    // an exact cosine, in RAM: named as such, not as reads.
                    if e.rerank_budget > 0 {
                        let _ = writeln!(
                            out,
                            "  rerank cosines {} width {}",
                            e.rerank_reads, e.rerank_budget
                        );
                    }
                }
            },
        }
        if let Some(e) = st.engine {
            visited += e.visited;
            candidates += e.candidates;
            if e.plan == SearchPlan::FlatScan {
                cosines += e.rerank_reads;
            } else {
                reads += e.rerank_reads;
            }
        }
        if let Some(f) = st.filter {
            let share = if st.rows == 0 {
                0.0
            } else {
                f.matched as f64 * 100.0 / st.rows as f64
            };
            let _ = write!(
                out,
                "  filter matched {} of {} ({share:.1}%) bytes {}",
                f.matched,
                st.rows,
                f.matched * 8
            );
            if let Some(e) = st.engine {
                let _ = write!(out, " plan {}", plan_name(e.plan));
                if e.plan == SearchPlan::IvfRoute {
                    let _ = write!(out, " shortlist {}", e.candidates);
                }
            }
            let _ = writeln!(out);
            matched += f.matched;
        } else if st.engine.is_some_and(|e| e.plan == SearchPlan::Walk) {
            let _ = writeln!(out, "  plan walk");
        }

        // The time line: only the phases this shard ran.
        let mut line = String::new();
        // Before the filter, because the filter could not run until this
        // one-off load put the payload index back in RAM.
        if let Some(p) = st.payload_index_ns {
            let _ = write!(line, " payload_index {}", ms(p));
            slowest(&mut t_payload_index, p);
        }
        if let Some(f) = st.filter {
            let _ = write!(line, " filter {}", ms(f.eval_ns));
            slowest(&mut t_filter, f.eval_ns);
        }
        if let Some(e) = st.engine {
            // The candidate phase: the graph walk, or the scan (of the match
            // set with the router's map and probe on the route; of the rows
            // on flat).
            let cand_ns = e.walk_ns + e.map_ns + e.route_ns + e.score_ns;
            let phase = if e.plan == SearchPlan::Walk {
                "walk"
            } else {
                "scan"
            };
            let _ = write!(line, " {phase} {}", ms(cand_ns));
            slowest(&mut t_cand, cand_ns);
            // A re-rank phase exists on disk always, and on flat when the
            // quantized path re-ranked (the exact path has none).
            if e.plan != SearchPlan::FlatScan || e.rerank_budget > 0 {
                let _ = write!(line, " rerank {}", ms(e.rerank_ns));
                slowest(&mut t_rerank, e.rerank_ns);
            }
            // Only the walk has a delta phase of its own; the filtered
            // plans score delta rows inside their scan.
            if e.plan == SearchPlan::Walk {
                let _ = write!(line, " delta {}", ms(e.delta_ns));
                slowest(&mut t_delta, e.delta_ns);
            }
            if e.prepare_ns > 0 {
                let _ = write!(line, " prepare {}", ms(e.prepare_ns));
                slowest(&mut t_prepare, e.prepare_ns);
            }
        }
        if let Some(p) = st.payload_ns {
            let _ = write!(line, " payload {}", ms(p));
            slowest(&mut t_payload, p);
        }
        if !line.is_empty() {
            let _ = writeln!(out, "  time{line}");
        }
    }
    let _ = writeln!(out, "total:");
    // The counts follow the phases: no walk anywhere, no `visited`; no
    // re-rank, no `rerank_reads` (disk) or `rerank_cosines` (flat); no
    // filter, no `matched`.
    let mut counts = String::new();
    if any_walk {
        let _ = write!(counts, " visited {visited}");
    }
    if t_cand.is_some() {
        let _ = write!(counts, " candidates {candidates}");
    }
    if t_rerank.is_some() {
        if reads > 0 || cosines == 0 {
            let _ = write!(counts, " rerank_reads {reads}");
        }
        if cosines > 0 {
            let _ = write!(counts, " rerank_cosines {cosines}");
        }
    }
    if t_filter.is_some() {
        let _ = write!(counts, " matched {matched}");
    }
    if !counts.is_empty() {
        let _ = writeln!(out, " {counts}");
    }
    let _ = write!(out, "  time");
    for (label, slot) in [
        ("payload_index", t_payload_index),
        ("filter", t_filter),
        ("candidates", t_cand),
        ("rerank", t_rerank),
        ("delta", t_delta),
        ("prepare", t_prepare),
        ("payload", t_payload),
    ] {
        if let Some(t) = slot {
            let _ = write!(out, " {label} {}", ms(t));
        }
    }
    if explained.probe.shards > 0 {
        // The identity probe of a routed search: the shards it asked and
        // what the round trip cost, or the most expensive phase of a routed
        // search stays invisible.
        let _ = write!(
            out,
            " probe {} shards {}",
            explained.probe.shards,
            ms(explained.probe.ns)
        );
    }
    let _ = writeln!(
        out,
        " merge {} wall {}",
        ms(explained.merge_ns),
        ms(wall.as_nanos() as u64)
    );
    out
}

/// `SKEG.VINDEX.INFO name`: the effective configuration of one index, as a
/// RESP3 map (a flat array of pairs on RESP2, the encoder's degrade).
///
/// Every value is read off what exists at INFO time; nothing is recorded
/// for it. `payload_fields` comes from one bounded read-side sample over
/// the whole index and says what was observed in it: `rows_considered` is
/// what the sample looked at, `payload_rows` how many of those had a blob
/// read, `sample_incomplete` whether a read failed or the byte budget cut
/// it short, `sample_coverage` the sample's share of the index. No count
/// is extrapolated from the sample: a boolean field seen twice in
/// sixty-four rows is two values, not two scaled to the index.
/// `base_written_at` is the filesystem write time of the live base graph:
/// a consolidate moves it, a flush does not, and so does an offline build
/// or a restore, which is why it is not called `last_consolidate`.
async fn skeg_vindex_info(name: &[u8], shards: &ShardSet, tenant: TenantId) -> Frame {
    let Ok(raw_name) = std::str::from_utf8(name) else {
        return Frame::Error("ERR SKEG.VINDEX.INFO name must be UTF-8".into());
    };
    let scoped = match scope_vindex_or_reject(tenant, raw_name) {
        Ok(s) => s,
        Err(frame) => return frame,
    };
    let row = match shards.vindex_info_scoped(&scoped).await {
        Ok(Some(row)) => row,
        Ok(None) => {
            return not_found_frame(raw_name);
        }
        Err(e) => return shard_error(&e, tenant),
    };
    let kind = match QuantKind::from_wire(row.kind).and_then(|k| k.wire_name()) {
        Some(k) => k,
        None => return Frame::Error(format!("ERR unexpected kind byte {} from shard", row.kind)),
    };
    let backend = match row.backend {
        0 => "flat",
        1 => "disk",
        other => return Frame::Error(format!("ERR unexpected backend byte {other} from shard")),
    };
    let key = |k: &str| Frame::Simple(k.to_owned());
    let int = |n: u64| Frame::Integer(i64::try_from(n).unwrap_or(i64::MAX));
    let optional_ms = |ms: u64| if ms == 0 { Frame::Null } else { int(ms) };
    // Per field, what was observed and over how many rows: a distinct count
    // inside a sample is a fact; a count extrapolated from it is not, and
    // none is offered. A field whose values hit the cap says so.
    let fields: Vec<(Frame, Frame)> = row
        .fields
        .iter()
        .map(|(field, values, truncated)| {
            let mut entry = vec![
                (key("observed_distinct"), int(values.len() as u64)),
                (key("payload_rows"), int(row.payload_rows)),
            ];
            if *truncated {
                entry.push((key("truncated"), Frame::Boolean(true)));
            }
            (key(field), Frame::Map(entry))
        })
        .collect();
    let coverage = if row.count == 0 {
        0.0
    } else {
        row.rows_considered as f64 / row.count as f64
    };
    let mut map = vec![
        (key("dim"), int(u64::from(row.dim))),
        (key("kind"), key(kind)),
        (key("backend"), key(backend)),
        (key("persistence"), key(row.persistence.wire_name())),
        (key("metric"), key(row.metric().name())),
        (
            key("graph"),
            row.graph().map_or(Frame::Null, |g| key(g.0.name())),
        ),
        (
            key("graph_space"),
            row.graph().map_or(Frame::Null, |g| key(g.1.name())),
        ),
        (
            key("rerank"),
            row.rerank().map_or(Frame::Null, |r| {
                Frame::Map(vec![
                    (key("mult"), int(u64::from(r.mult))),
                    (key("floor"), int(u64::from(r.floor))),
                    (key("stop"), Frame::Boolean(r.stop)),
                ])
            }),
        ),
        (
            key("cache_size"),
            row.cache_mib().map_or(Frame::Null, |mib| int(mib.into())),
        ),
        (key("r"), int(u64::from(row.r))),
        (key("l"), int(u64::from(row.l))),
        (key("count"), int(row.count)),
        (key("bytes_disk"), row.bytes_disk.map_or(Frame::Null, int)),
        (key("bytes_ram"), int(row.bytes_ram)),
        (key("bytes_mapped"), int(row.bytes_mapped)),
        (
            key("graph_backing"),
            key(backing(row.graph_heap, row.graph_mapped)),
        ),
        (
            key("codes_backing"),
            key(backing(row.codes_heap, row.codes_mapped)),
        ),
        (key("query_cache_bytes"), int(row.query_cache_heap)),
        (key("query_cache_budget"), int(row.query_cache_budget)),
        (key("created_at"), optional_ms(row.created_ms)),
        // The index's identity, to compare and not to read: one index keeps
        // it for its whole life, and a drop and re-create under the same
        // configuration gets another. `null` for a store written before
        // identities existed, which records none and cannot be given one.
        (
            key("incarnation"),
            if crate::shard::IndexGeneration::new(row.generation).is_legacy() {
                Frame::Null
            } else {
                Frame::Bulk(Bytes::from(format!("{:032x}", row.generation)))
            },
        ),
        (key("base_written_at"), optional_ms(row.base_written_ms)),
        // The engine's own answer, any shard: delta, a flush in flight,
        // runs, tombstones. Restating it here from the counts missed the
        // flush in flight.
        (key("dirty"), Frame::Boolean(row.dirty)),
        (key("rows_considered"), int(row.rows_considered)),
        (key("payload_rows"), int(row.payload_rows)),
        (
            key("sample_incomplete"),
            Frame::Boolean(row.sample_incomplete),
        ),
        (key("sample_coverage"), Frame::Double(coverage)),
        (key("payload_fields"), Frame::Map(fields)),
        (
            key("payload_fields_truncated"),
            Frame::Boolean(row.fields_truncated),
        ),
    ];
    map.extend(row.ram.named().map(|(name, bytes)| (key(name), int(bytes))));
    Frame::Map(map)
}

async fn skeg_vindex_list(shards: &ShardSet, tenant: TenantId) -> Frame {
    let prefix = if tenant.is_zero() {
        None
    } else {
        Some(format!("{tenant}::"))
    };
    match shards.vindex_list().await {
        Ok(rows) => {
            let mut body = String::new();
            for row in rows {
                let (name, dim, kind, backend, n_vectors) =
                    (row.name, row.dim, row.kind, row.backend, row.n_vectors);
                let visible_name: &str = if let Some(p) = prefix.as_deref() {
                    match name.strip_prefix(p) {
                        Some(rest) => rest,
                        None => continue, // belongs to another tenant
                    }
                } else {
                    if name.contains("::") {
                        continue; // tenant-scoped name, hidden from ZERO
                    }
                    &name
                };
                let kind_label = match QuantKind::from_wire(kind).and_then(|k| k.wire_name()) {
                    Some(name) => name,
                    None => {
                        return Frame::Error(format!("ERR unexpected kind byte {kind} from shard"));
                    }
                };
                let backend_label = match backend {
                    0 => "flat",
                    1 => "disk",
                    other => {
                        return Frame::Error(format!(
                            "ERR unexpected backend byte {other} from shard"
                        ));
                    }
                };
                // `resident` is not decoration: every count on this line is
                // summed over the resident shards only, so anything less than
                // all of them means the numbers are a partial reading.
                body.push_str(&format!(
                    "name={visible_name} dim={dim} kind={kind_label} backend={backend_label} \
                     n_vectors={n_vectors} delta={} runs={} run_rows={} tombs={} base={} \
                     resident={}/{}\n",
                    row.delta,
                    row.runs,
                    row.run_rows,
                    row.tombs,
                    row.base,
                    row.shards_resident,
                    row.shards_total,
                ));
            }
            Frame::Bulk(Bytes::from(body))
        }
        Err(e) => shard_error(&e, tenant),
    }
}

/// Per-shard stats breakdown. Returns a multi-line bulk string with one
/// row per shard, formatted as `shard=N cache_bytes=X evictions=Y
/// n_keys=Z budget=W`. Easy to parse from redis-cli; the TUI (skeg-top)
/// uses the binary `Op::Shards` for a typed response instead.
async fn skeg_shards(shards: &ShardSet) -> Frame {
    match shards.stats_per_shard().await {
        Ok(rows) => {
            let mut body = String::new();
            for r in rows {
                body.push_str(&format!(
                    "shard={} cache_bytes={} evictions={} n_keys={} budget={}\n",
                    r.shard_id, r.cache_bytes, r.cache_evictions, r.n_keys, r.cache_budget,
                ));
            }
            Frame::Bulk(Bytes::from(body))
        }
        Err(e) => shard_error(&e, TenantId::ZERO),
    }
}

/// Report the tenant identity bound to this connection. Useful for
/// drivers that want to assert their AUTH succeeded, and for tests.
fn skeg_whoami(tenant: TenantId, tenancy_enabled: bool) -> Frame {
    let mode = if tenancy_enabled {
        "tenant-aware"
    } else {
        "single-tenant"
    };
    let body = format!("tenant={tenant} mode={mode}");
    Frame::Bulk(Bytes::from(body))
}

/// Placeholder for `SKEG.AUTH <token>` token-based auth. The wire form
/// will pair with `SKEG.AUTH ISSUE` and a per-request token-bearer
/// header in the binary protocol. Reserved here so a client probing the
/// command surface gets a stable error rather than an unknown-command
/// 404.
fn skeg_auth(_args: &[Bytes]) -> Frame {
    Frame::Error("ERR SKEG.AUTH is reserved; use HELLO 2|3 AUTH user pass for now (v0.2)".into())
}

/// `SKEG.STATS`: the cache summary line, this process's own cost, then the
/// whole telemetry dump.
///
/// Takes no budget any more. The governor and the ingress class publish
/// themselves to the telemetry registry the dump reads, so this reply and a
/// `/metrics` scrape carry the same series by construction rather than
/// because two blocks of formatting were kept in step by hand.
async fn skeg_stats(shards: &ShardSet) -> Frame {
    match shards.stats().await {
        Ok(s) => {
            // Combine the legacy single-line cache summary with the
            // full Prometheus-flavoured telemetry dump. The first line is
            // kept verbatim so existing redis-cli scripts that grep for
            // `cache_bytes=` keep working; the rest is the telemetry
            // section, separated by a blank line.
            let cache_line = format!(
                "cache_bytes={} evictions={} n_keys={} budget={}",
                s.cache_bytes, s.cache_evictions, s.n_keys, s.cache_budget,
            );
            // Self-reported process cost, Prometheus-standard names: the
            // engine says what it uses instead of every operator deriving it
            // from ps. CPU is cumulative; consumers take window deltas.
            // Descriptors: one per vlog segment and per vindex segment file,
            // so an operator needs to see headroom BEFORE "too many open
            // files" turns into a failed open.
            // The memory budget and the ingress class report themselves,
            // through the same dump both surfaces read, rather than being
            // assembled by hand here. Assembled here, `/metrics` - the
            // surface an operator actually scrapes - could not see either of
            // them: the two numbers that say whether the server is about to
            // start refusing would be visible only to whoever typed a Redis
            // command. Parity is a property of the code rather than of
            // somebody remembering to copy a block.
            let (fd_soft, _fd_hard) = skeg_platform::fd_limit();
            let fd_open = skeg_platform::open_fd_count();
            let process = format!(
                "# TYPE process_resident_memory_bytes gauge\n\
                 process_resident_memory_bytes {}\n\
                 # TYPE process_cpu_seconds_total counter\n\
                 process_cpu_seconds_total {:.3}\n\
                 # TYPE process_max_fds gauge\n\
                 process_max_fds {fd_soft}\n{}",
                skeg_platform::rss_bytes(),
                skeg_platform::cpu_seconds(),
                fd_open.map_or(String::new(), |n| format!(
                    "# TYPE process_open_fds gauge\nprocess_open_fds {n}\n"
                )),
            );
            let body = format!(
                "{cache_line}\n\n{process}\n{}",
                skeg_telemetry::stats::dump_text()
            );
            Frame::Bulk(Bytes::from(body))
        }
        Err(e) => shard_error(&e, TenantId::ZERO),
    }
}

/// The RESP3 error line for a shard error.
///
/// The first word of a RESP error IS the code - `ERR`, `WRONGTYPE`,
/// `LOADING` - and that is what a client routes on. Prefixing `ERR` in front
/// of a condition the caller should RETRY turns it into a generic failure it
/// should not, which is the whole difference between backpressure and an
/// error.
///
/// Deciding this by looking at the FIRST FOURTEEN BYTES of a string a shard
/// wrote, against a table of known code words, would be wrong in two ways
/// beyond the obvious: a refusal that forgets to write the word loses its
/// classification silently, and the native handler has no equivalent - a
/// prefix is not something an error code byte can be derived from. So the
/// refusal arrives typed and composes its own line, and the native handler
/// derives its byte from the same classification.
///
/// Exhaustive: a variant added to `ShardError` does not compile until
/// somebody says which code word it carries.
/// The one sentence a missing index gets on this wire, from every command
/// that names one.
fn not_found_frame(public_name: &str) -> Frame {
    Frame::Error(format!(
        "ERR [NOT_FOUND] vindex '{public_name}' not found; SKEG.VINDEX.LIST lists the indexes you can see"
    ))
}

/// A permanent refusal decided from a typed value: `ERR`, its code in
/// brackets, the reason. The codes are the contract's table; a client reads
/// the code, never the reason.
fn typed_err(code: &'static str, reason: &str) -> Frame {
    Frame::Error(format!("ERR [{code}] {reason}"))
}

fn shard_error(e: &crate::shard::ShardError, tenant: TenantId) -> Frame {
    // The log level is decided PER ARM, not once at the top. A refusal is
    // caused by the caller and arrives as fast as the caller can send: it
    // goes to `debug!` with a sampled `warn!`, and the
    // per-kind counters carry the volume. A fault the SERVER had - storage,
    // an unreachable shard - keeps every one of its warn lines, because
    // there is no client throttling those and an operator needs each one.
    match e {
        crate::shard::ShardError::Admission(a) => {
            crate::admission::log_refusal(a);
            Frame::Error(a.wire_message())
        }
        // Only a conversion's store refuses so, and none is served; as the
        // memory refusal it is.
        crate::shard::ShardError::ConvertedFlush(m) => {
            let a = crate::admission::AdmissionError::MemoryAtWrite(*m);
            crate::admission::log_refusal(&a);
            Frame::Error(a.wire_message())
        }
        // A full VSEARCH pool is an admission refusal that predates the
        // enum, so it is mapped to its classification here rather than
        // classified here: the retryable bit is still decided in one place.
        crate::shard::ShardError::Busy => {
            let busy = crate::admission::AdmissionError::Busy;
            crate::admission::log_refusal(&busy);
            Frame::Error(busy.wire_message())
        }
        // The same retryable word and code as `Busy`, with the reason that
        // is true for a whole-row read.
        e @ crate::shard::ShardError::RowKeptChanging { .. } => {
            tracing::debug!(error = %e, "a whole-row read kept seeing the row change");
            Frame::Error(format!("BACKPRESSURE [BUSY] {e}"))
        }
        crate::shard::ShardError::InvalidRequest(msg) => {
            crate::admission::debug_assert_not_a_smuggled_refusal(msg);
            crate::admission::log_invalid_request(msg);
            typed_err("INVALID", msg)
        }
        // A name that exists is the caller's mistake, not the server's
        // fault: the same class as an invalid request.
        // As are a name that exists already, one that does not exist, and a
        // vector of the wrong dimension. The shard reports its scoped name;
        // the client gets its public one, and the remedy this wire can run.
        crate::shard::ShardError::AlreadyExists(index) => {
            let msg = format!(
                "vindex '{}' already exists",
                public_vindex_name(tenant, index)
            );
            crate::admission::log_invalid_request(&msg);
            typed_err("EXISTS", &msg)
        }
        crate::shard::ShardError::NotFound { index } => {
            let public = public_vindex_name(tenant, index);
            crate::admission::log_invalid_request(&format!("vindex '{public}' not found"));
            not_found_frame(&public)
        }
        crate::shard::ShardError::DimMismatch {
            index,
            expected,
            got,
        } => {
            let public = public_vindex_name(tenant, index);
            let msg = format!(
                "vector dim mismatch: index '{public}' expects {expected}, got {got} \
                 (SKEG.VINDEX.INFO {public})"
            );
            crate::admission::log_invalid_request(&msg);
            typed_err("DIM_MISMATCH", &msg)
        }
        // The server's fault, said as such, with the public name and no
        // diagnosis: paths and I/O errors were logged where they happened.
        crate::shard::ShardError::IndexUnreadable { index } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: vindex '{public}' is registered but cannot be opened"
            ))
        }
        crate::shard::ShardError::IndexStateUnknown { index } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: whether vindex '{public}' exists cannot be determined"
            ))
        }
        crate::shard::ShardError::ShardsDisagree { index } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: the shards disagree about vindex '{public}'"
            ))
        }
        crate::shard::ShardError::IndexInconsistent { index } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: the shards hold different incarnations or configurations \
                 of vindex '{public}'"
            ))
        }
        crate::shard::ShardError::IndexPredatesGenerations { index, convertible } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: vindex '{public}' predates index generations: its \
                 copies cannot be certified as one index; {}",
                if *convertible {
                    crate::shard::convert_remedy!()
                } else {
                    crate::shard::legacy_remedy!()
                }
            ))
        }
        crate::shard::ShardError::IndexNeedsConversion { index, form } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [NEEDS_CONVERSION] storage error: vindex '{public}' {} and takes no writes; {}",
                form.what(),
                form.remedy()
            ))
        }
        crate::shard::ShardError::IndexIncomplete { index, held, of } => {
            warn!("shard error: {e}");
            let public = public_vindex_name(tenant, index);
            Frame::Error(format!(
                "ERR [INDEX_FAULT] storage error: vindex '{public}' is held by {held} of {of} shards; a partial \
                 index is neither served nor reported as missing"
            ))
        }
        crate::shard::ShardError::Unavailable => {
            warn!("shard error: {e}");
            typed_err("STORAGE", &e.to_string())
        }
        crate::shard::ShardError::Storage(msg) => {
            crate::admission::debug_assert_not_a_smuggled_refusal(msg);
            warn!("shard error: {e}");
            typed_err("STORAGE", &e.to_string())
        }
    }
}

/// `INCRBY` / `DECRBY` body after the parser has unpacked the delta
/// and the dispatcher has folded the sign for `DECRBY`. The legacy
/// `kv_incrby_arg` path that re-parsed the integer is gone now that
/// `skeg-resp3` carries the typed `delta: i64`.
async fn kv_incrby_apply(key: &Bytes, delta: i64, shards: &ShardSet, tenant: TenantId) -> Frame {
    let k = scope_key(tenant, key);
    incr_apply(k.as_bytes(), delta, shards, k.accounting_tenant()).await
}

/// `SELECT db`. Skeg has one logical DB; only index 0 succeeds.
fn kv_select_db(db: i64) -> Frame {
    if db == 0 {
        Frame::ok()
    } else {
        Frame::Error("ERR DB index out of range (skeg only supports DB 0)".into())
    }
}

/// One connection's side of a KV read's admission: the budget the reply has
/// to fit inside, and what the rest of the connection already holds.
///
/// `GET`/`MGET` are the one command shape whose reply size is knowable from
/// the STORE but not from the request (`reply_upper_bound` returns `None` for
/// them, and the only request-derived bound - `MAX_BULK_LEN` per key - refuses
/// ordinary four-key requests under any realistic class). The size is
/// knowable, though: it is in the index, one lookup per key and no read. So
/// these two go the other way round from every other command - they ask the
/// store how big the answer is, reserve THAT, and only then fetch it.
pub(crate) struct ReadAdmission<'a> {
    budget: &'a mut ConnectionBudget,
    /// Buffer-capacity bytes this connection already holds, which the
    /// reservation sits on top of. The same figure `flush_reply` is later
    /// given as `other_capacity`, so the charge taken here is the one the
    /// flush finds already paid.
    held: usize,
    /// The most reply bytes ONE frame of this wire can carry, when the wire
    /// has such a ceiling. RESP3 has none; the native protocol's frame is
    /// `MAX_FRAME_SIZE`, and a reply larger than that would be built, charged,
    /// and then unparseable by every conforming client. Checked against the
    /// measured sum before anything is fetched.
    reply_cap: Option<usize>,
    /// The connection's work token when its budget is a [`HeldForWork`]: the
    /// read's shard requests carry it until the shard is done with them.
    work: Option<crate::shard::WorkHold>,
}

impl<'a> ReadAdmission<'a> {
    pub(crate) fn new(budget: &'a mut ConnectionBudget, held: usize) -> Self {
        Self {
            budget,
            held,
            reply_cap: None,
            work: None,
        }
    }

    /// The same admission, its shard calls holding `token` until they end.
    pub(crate) fn with_work(mut self, token: crate::shard::WorkHold) -> Self {
        self.work = Some(token);
        self
    }

    /// The connection's work token, for a read dispatched outside
    /// [`fetch_within_budget`].
    pub(crate) fn work(&self) -> Option<crate::shard::WorkHold> {
        self.work.clone()
    }

    /// The same admission, with a per-frame ceiling on the reply.
    pub(crate) fn with_reply_cap(mut self, cap: usize) -> Self {
        self.reply_cap = Some(cap);
        self
    }
}

/// Why a KV read did not happen. WIRE-NEUTRAL on purpose: both listeners run
/// the same preflight and each renders the answer in its own protocol, so the
/// classification cannot drift between them by being written down twice.
pub(crate) enum ReadRefusal {
    /// The server refused the reply before it was built.
    Admission(crate::admission::AdmissionError),
    /// The store could not answer.
    Shard(crate::shard::ShardError),
}

/// The refusal for a read whose size arithmetic does not fit a `usize`.
///
/// Unreachable with `u32` record sizes short of 2^32 keys in one request, and
/// typed anyway: an admission decision that can only be taken by overflowing
/// is an admission decision nobody took.
fn read_sum_overflow(keys: usize) -> ReadRefusal {
    skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRefused);
    ReadRefusal::Admission(crate::admission::AdmissionError::RequestTooLarge {
        what: "summed KV reply bytes",
        limit: u64::MAX,
        got: keys as u64,
    })
}

/// A read refusal as a RESP3 error frame. The native listener renders the
/// same value as an `Err` frame with a code byte; neither invents its own
/// classification.
fn read_refusal_frame(refusal: &ReadRefusal) -> Frame {
    match refusal {
        ReadRefusal::Admission(a) => Frame::Error(a.wire_message()),
        // A KV refusal names no index, so no tenant is needed to descope one.
        ReadRefusal::Shard(e) => shard_error(e, TenantId::ZERO),
    }
}

/// The largest number of keys one `MGET` may name.
///
/// A key costs about nine bytes on the wire (`$1\r\nk\r\n`) and about
/// [`PREFLIGHT_BYTES_PER_KEY`] in the structures that answer it, so without a
/// ceiling the request side of that ratio is the cheap side - the same shape
/// `MAX_VMSET_ITEMS` already caps for writes, and the same typed refusal. It
/// also bounds the shard batch: `value_sizes` and `mget_bounded` are ONE
/// `ShardReq` each, so an unbounded key count is an unbounded amount of work
/// for one shard worker to do before it looks at anything else.
pub(crate) const MAX_MGET_KEYS: usize = 4096;

/// What one key of a KV read costs the server BEFORE a byte of any value is
/// read: the scoped key's `Bytes` handle handed to the shard set, the per-shard
/// bucket entry, the `u32` size that comes back, and the `(index, key, bound)`
/// triple of the bounded batch - each with its own vector's growth slack.
///
/// Deliberately generous and deliberately a constant: it bounds a
/// RESERVATION, not an allocation, and under-charging here is exactly the
/// hole it exists to close.
const PREFLIGHT_BYTES_PER_KEY: usize = 256;

/// Take (or extend) this read's reservation. `grow_to` holds AT LEAST the
/// figure given, so calling it again with a larger one extends rather than
/// replaces.
fn reserve_read(
    admission: &mut Option<&mut ReadAdmission<'_>>,
    want: usize,
) -> Result<(), ReadRefusal> {
    let Some(admission) = admission.as_mut() else {
        return Ok(());
    };
    let Some(target) = admission.held.checked_add(want) else {
        return Err(read_sum_overflow(want));
    };
    match admission.budget.grow_to(target) {
        Ok(()) => Ok(()),
        Err(e) => {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRefused);
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedGrowth);
            Err(ReadRefusal::Admission(
                crate::admission::AdmissionError::from(e),
            ))
        }
    }
}

/// The reply's frame shape, sized before it exists: one node per key plus the
/// array that holds them, which is exactly what `frame_upper_bound` will later
/// measure on the real `Frame`.
fn reply_bound_for(sizes: &[u32]) -> Option<usize> {
    let mut want = FRAME_NODE_OVERHEAD;
    for &size in sizes {
        want = want.checked_add((size as usize).checked_add(FRAME_NODE_OVERHEAD)?)?;
    }
    Some(want)
}

/// `value_sizes`, its shard requests carrying `work` when there is one: a
/// cancelled caller drops its side, the shard keeps the credit until it is
/// done with the request.
async fn sizes_holding(
    work: Option<crate::shard::WorkHold>,
    shards: &ShardSet,
    owner: u128,
    bytes: Vec<Bytes>,
) -> (Vec<Bytes>, Result<Vec<u32>, crate::shard::ShardError>) {
    let tenant = shards.tenant(owner);
    let sizes = tenant.value_sizes(&bytes);
    let r = match work {
        Some(hold) => crate::shard::holding(hold, sizes).await,
        None => sizes.await,
    };
    (bytes, r)
}

/// `mget_bounded`, carrying `work` as [`sizes_holding`] does.
async fn read_holding(
    work: Option<crate::shard::WorkHold>,
    shards: &ShardSet,
    owner: u128,
    bytes: Vec<Bytes>,
    sizes: Vec<u32>,
) -> (
    (Vec<Bytes>, Vec<u32>),
    Result<Vec<BoundedGet>, crate::shard::ShardError>,
) {
    let tenant = shards.tenant(owner);
    let read = tenant.mget_bounded(&bytes, &sizes);
    let r = match work {
        Some(hold) => crate::shard::holding(hold, read).await,
        None => read.await,
    };
    ((bytes, sizes), r)
}

/// Measure, reserve, fetch - in that order: no value is fetched before its
/// size is charged.
///
/// Every value's length comes from the index (`value_sizes`: one hashmap
/// lookup per key, no segment touched, nothing allocated for a value); the
/// sum is taken with checked arithmetic and reserved against the connection
/// budget; only then is a byte of any value read, and each read is bounded by
/// the size that was reserved for it so a concurrent overwrite cannot make the
/// measurement stale (`mget_bounded` -> `VLog::get_bounded`, which checks the
/// same `IndexEntry` the `pread` allocates from).
///
/// Three things happen before the first per-key allocation, in this order: the
/// arity cap, the reservation for the preflight's OWN per-key structures, and
/// only then their construction. Reserving the reply and not the machinery
/// that produces it leaves a request whose cheapest part is the wire.
///
/// A measurement that goes stale is RETRIED once, not refused. The guard is
/// fail-closed by construction - a record past its bound is never read - but
/// failing closed on a legitimate four-byte `GET` because another client
/// happened to write that key is a denial of service the client cannot fix,
/// and it happened: 4 refusals in 4000 reads under a writer alternating 1 KiB
/// and 256 KiB, and with certainty for a key created inside the window, whose
/// measured size is 0. So: re-measure, re-reserve, fetch again. Only a value
/// that has moved AGAIN in the second window is refused, and then as a
/// retryable condition naming the value, because the request was never the
/// problem.
///
/// `Err` is the refusal to send back, and when it is returned nothing was
/// fetched that the connection had not already been granted.
pub(crate) async fn fetch_within_budget(
    keys: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    admission: Option<&mut ReadAdmission<'_>>,
) -> Result<Vec<Option<Bytes>>, ReadRefusal> {
    // Before ANY allocation proportional to the key count, including this
    // function's own.
    if keys.len() > MAX_MGET_KEYS {
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRefused);
        return Err(ReadRefusal::Admission(
            crate::admission::AdmissionError::RequestTooLarge {
                what: "keys in one KV read",
                limit: MAX_MGET_KEYS as u64,
                got: keys.len() as u64,
            },
        ));
    }
    let mut admission = admission;
    let Some(preflight) = keys.len().checked_mul(PREFLIGHT_BYTES_PER_KEY) else {
        return Err(read_sum_overflow(keys.len()));
    };
    reserve_read(&mut admission, preflight)?;
    // Before the keys and the values: locals drop in reverse order, so a
    // cancelled read frees them before its hold on their credit.
    let work = admission.as_ref().and_then(|a| a.work.clone());

    let bytes: Vec<Bytes> = keys.iter().map(|k| scope_key(tenant, k).bytes).collect();
    let owner = tenant_u128(tenant);

    let (mut bytes, sizes) = sizes_holding(work.clone(), shards, owner, bytes).await;
    let mut sizes = match sizes {
        Ok(sizes) => sizes,
        Err(e) => return Err(ReadRefusal::Shard(e)),
    };

    // Two attempts: the measurement, and one re-measurement if a value moved
    // under it. Not a loop until it works - that would let a client hold a
    // shard worker for as long as another client keeps writing.
    for attempt in 0..2 {
        let Some(reply) = reply_bound_for(&sizes) else {
            return Err(read_sum_overflow(keys.len()));
        };
        if let Some(cap) = admission.as_ref().and_then(|a| a.reply_cap)
            && reply > cap
        {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRefused);
            return Err(ReadRefusal::Admission(
                crate::admission::AdmissionError::RequestTooLarge {
                    what: "reply bytes in one frame",
                    limit: cap as u64,
                    got: reply as u64,
                },
            ));
        }
        let Some(want) = preflight.checked_add(reply) else {
            return Err(read_sum_overflow(keys.len()));
        };
        reserve_read(&mut admission, want)?;

        let (back, got) = read_holding(work.clone(), shards, owner, bytes, sizes).await;
        (bytes, sizes) = back;
        let got = match got {
            Ok(got) => got,
            Err(e) => return Err(ReadRefusal::Shard(e)),
        };

        let mut out = Vec::with_capacity(got.len());
        let mut moved = None;
        for (i, slot) in got.into_iter().enumerate() {
            match slot {
                BoundedGet::Missing => out.push(None),
                BoundedGet::Found(v) => out.push(Some(v)),
                // The window the bound exists to close: between the
                // measurement and the read, somebody rewrote this key with a
                // larger value. Nothing was read for it.
                BoundedGet::Oversize { record_bytes } => {
                    moved = Some((sizes.get(i).copied().unwrap_or(0), record_bytes));
                    break;
                }
            }
        }
        // Staleness on demand, for the test that must prove the retry answers.
        // Behind the feature AND built only there: the production path must not
        // spend a byte or a branch on it.
        #[cfg(any(test, feature = "failpoints"))]
        {
            if attempt == 0 && moved.is_none() {
                let armed = keys.iter().position(|key| {
                    crate::fp_ingress!(
                        crate::failpoint::IngressFailpoint::StaleReadMeasurement,
                        &String::from_utf8_lossy(key)
                    )
                });
                if let Some(i) = armed {
                    moved = Some((sizes.get(i).copied().unwrap_or(0), u32::MAX));
                }
            }
        }
        let Some((measured, found)) = moved else {
            return Ok(out);
        };
        if attempt == 0 {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRemeasured);
            // Re-measure everything, not just the key that moved: the second
            // probe costs one lookup per key and no IO, and a second stale
            // entry elsewhere in the batch would only send us round again.
            let (back, again) = sizes_holding(work.clone(), shards, owner, bytes).await;
            bytes = back;
            sizes = match again {
                Ok(sizes) => sizes,
                Err(e) => return Err(ReadRefusal::Shard(e)),
            };
            continue;
        }
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::KvReadRefused);
        return Err(ReadRefusal::Admission(
            crate::admission::AdmissionError::ValueChangedUnderRead {
                measured: u64::from(measured),
                found: u64::from(found),
            },
        ));
    }
    // Unreachable: both arms of the loop above either return or `continue`,
    // and the second iteration cannot `continue`. Written as a refusal rather
    // than an `unreachable!` because a panic on the read path is a worse
    // answer than a retryable error, whatever a future edit does to the loop.
    Err(ReadRefusal::Admission(
        crate::admission::AdmissionError::Busy,
    ))
}

async fn kv_get(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    admission: Option<&mut ReadAdmission<'_>>,
) -> Frame {
    if args.len() != 1 {
        return Frame::Error("ERR wrong number of arguments for 'GET'".into());
    }
    match fetch_within_budget(args, shards, tenant, admission).await {
        Ok(mut values) => match values.pop().flatten() {
            Some(v) => Frame::Bulk(v),
            None => Frame::Null,
        },
        Err(refusal) => read_refusal_frame(&refusal),
    }
}

async fn kv_set(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    ctx: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    if args.len() != 2 {
        return Frame::Error("ERR wrong number of arguments for 'SET'".into());
    }
    let k = scope_key(tenant, &args[0]);
    // Disk quota from the pluggable backend; `None` skips enforcement.
    let disk_limit = ctx.and_then(|b| b.limits(tenant).max_disk_bytes);
    match shards
        .tenant(k.accounting_tenant())
        .with_disk_limit(disk_limit)
        .set(k.as_bytes(), &args[1], DEFAULT_DURABILITY)
        .await
    {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

/// `APPEND key value` => integer reply with the new value length. Creates the
/// key (like SET) when absent.
async fn kv_append(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    ctx: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    if args.len() != 2 {
        return Frame::Error("ERR wrong number of arguments for 'APPEND'".into());
    }
    let k = scope_key(tenant, &args[0]);
    let disk_limit = ctx.and_then(|b| b.limits(tenant).max_disk_bytes);
    match shards
        .tenant(k.accounting_tenant())
        .with_disk_limit(disk_limit)
        .append(k.as_bytes(), &args[1], DEFAULT_DURABILITY)
        .await
    {
        Ok(len) => Frame::Integer(len as i64),
        Err(e) => shard_error(&e, tenant),
    }
}

async fn kv_del(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.is_empty() {
        return Frame::Error("ERR wrong number of arguments for 'DEL'".into());
    }
    // Every key before the first delete: a reserved one refuses them all.
    if args
        .iter()
        .any(|key| crate::shard::is_reserved_key(scope_key(tenant, key).as_bytes()))
    {
        return shard_error(&crate::shard::reserved_key_refused(), tenant);
    }
    let mut count: i64 = 0;
    for key in args {
        let k = scope_key(tenant, key);
        match shards.del(k.as_bytes(), DEFAULT_DURABILITY).await {
            Ok(true) => count += 1,
            Ok(false) => {}
            Err(e) => return shard_error(&e, tenant),
        }
    }
    Frame::Integer(count)
}

async fn kv_exists(args: &[Bytes], shards: &ShardSet, tenant: TenantId) -> Frame {
    if args.is_empty() {
        return Frame::Error("ERR wrong number of arguments for 'EXISTS'".into());
    }
    // Counted from the index, not from the values. `EXISTS k1 ... kn` used
    // to fetch every value in full and then throw them away - the same
    // unbudgeted materialisation the read path refuses, for an answer that is a single
    // integer. A record size is `padded_record_size`, which is never zero for
    // a live key (it covers the record header before it covers a byte of
    // value), so a zero here means absent and nothing else.
    let scoped: Vec<Bytes> = args
        .iter()
        .map(|k| scope_key(tenant, k).as_bytes().clone())
        .collect();
    match shards
        .tenant(tenant_u128(tenant))
        .value_sizes(&scoped)
        .await
    {
        Ok(sizes) => Frame::Integer(sizes.iter().filter(|s| **s > 0).count() as i64),
        Err(e) => shard_error(&e, tenant),
    }
}

async fn kv_mget(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    admission: Option<&mut ReadAdmission<'_>>,
) -> Frame {
    if args.is_empty() {
        return Frame::Error("ERR wrong number of arguments for 'MGET'".into());
    }
    match fetch_within_budget(args, shards, tenant, admission).await {
        Ok(values) => Frame::Array(
            values
                .into_iter()
                .map(|v| v.map_or(Frame::Null, Frame::Bulk))
                .collect(),
        ),
        Err(refusal) => read_refusal_frame(&refusal),
    }
}

async fn kv_mset(
    args: &[Bytes],
    shards: &ShardSet,
    tenant: TenantId,
    ctx: Option<&Arc<dyn TenantBackend>>,
) -> Frame {
    if args.is_empty() || args.len() % 2 != 0 {
        return Frame::Error("ERR wrong number of arguments for 'MSET'".into());
    }
    // Scope every key up front (the owned keys back the borrows below), then
    // hand the whole set to `mset`, which writes ONE atomic batch - and
    // refuses the command with `CROSSSLOT` if the scoped keys do not all
    // route to one shard, before any of it runs. Scoping happens first
    // because it is the scoped key that routes: two tenants sending the same
    // key names do not necessarily span the same shards.
    let scoped: Vec<_> = args.chunks(2).map(|c| scope_key(tenant, &c[0])).collect();
    let pairs: Vec<(&[u8], &[u8])> = scoped
        .iter()
        .zip(args.chunks(2))
        .map(|(k, c)| (k.as_bytes().as_ref(), c[1].as_ref()))
        .collect();
    // Every key of one MSET is scoped under the SAME connection tenant, so
    // one lookup covers the whole batch - same disk quota, same source, as
    // a single SET's.
    let accounting_tenant = scoped
        .first()
        .map_or(tenant_u128(tenant), ScopedKey::accounting_tenant);
    let disk_limit = ctx.and_then(|b| b.limits(tenant).max_disk_bytes);
    match shards
        .mset_with_disk_limit(&pairs, DEFAULT_DURABILITY, accounting_tenant, disk_limit)
        .await
    {
        Ok(()) => Frame::ok(),
        Err(e) => shard_error(&e, tenant),
    }
}

async fn kv_incr_by(args: &[Bytes], shards: &ShardSet, sign: i64, tenant: TenantId) -> Frame {
    if args.len() != 1 {
        return Frame::Error("ERR wrong number of arguments for 'INCR/DECR'".into());
    }
    let k = scope_key(tenant, &args[0]);
    incr_apply(k.as_bytes(), sign, shards, k.accounting_tenant()).await
}

async fn incr_apply(key: &Bytes, delta: i64, shards: &ShardSet, tenant: u128) -> Frame {
    use skeg_core::counter::Refused;
    // A KV error names no index, so no tenant is needed to descope one.
    match shards
        .tenant(tenant)
        .incr_by(key, delta, DEFAULT_DURABILITY)
        .await
    {
        Ok(Ok(new)) => Frame::Integer(new),
        Ok(Err(Refused::NotInteger)) => {
            typed_err("NOT_INTEGER", "value is not an integer or out of range")
        }
        Ok(Err(Refused::Overflow)) => {
            typed_err("INTEGER_OVERFLOW", "increment or decrement would overflow")
        }
        Err(e) => shard_error(&e, TenantId::ZERO),
    }
}

#[cfg(test)]
#[path = "resp3_keyspace_tests.rs"]
mod keyspace_tests;

#[cfg(test)]
#[path = "resp3_payload_credit_tests.rs"]
mod payload_credit_tests;

#[cfg(test)]
mod tests {

    /// An idle or between-frames socket (`buffered == 0`) must not pin more
    /// than a few KiB of decoder capacity - the connection semaphore's
    /// default limit means hundreds of these can be idle at once.
    /// An ingress budget over a headroom the test dictates, for the call
    /// sites that need one and are not testing it.
    fn test_ingress() -> Arc<crate::ingress::IngressBudget> {
        #[derive(Debug)]
        struct Fixed(crate::memory::Headroom);
        impl crate::memory::MemorySource for Fixed {
            fn headroom(&self) -> crate::memory::Headroom {
                self.0
            }
        }
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(Fixed(crate::memory::Headroom::Known(64 << 20))),
                None,
                Some(0),
            )
            .expect("a governor"),
        );
        let budget = Arc::new(crate::ingress::IngressBudget::new(
            governor,
            None,
            None,
            None,
            u64::from(u32::MAX),
        ));
        // What `Server::with_ingress_budget` does for a real listener: a
        // budget nothing registered is a budget `SKEG.STATS` cannot see, and
        // that is the property under test.
        budget.register_metrics();
        budget
    }

    /// An ingress budget whose class is far too small for a maximum reply, so
    /// the overshoot path can be driven without a megabyte-sized fixture.
    fn tiny_ingress() -> Arc<crate::ingress::IngressBudget> {
        #[derive(Debug)]
        struct Fixed(crate::memory::Headroom);
        impl crate::memory::MemorySource for Fixed {
            fn headroom(&self) -> crate::memory::Headroom {
                self.0
            }
        }
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(Fixed(crate::memory::Headroom::Known(1 << 20))),
                None,
                Some(0),
            )
            .expect("a governor"),
        );
        Arc::new(crate::ingress::IngressBudget::new(
            governor,
            None,
            Some(crate::ingress::CHUNK_BYTES),
            None,
            u64::from(u32::MAX),
        ))
    }

    #[test]
    fn read_reserve_idle_is_small() {
        assert!(super::read_reserve(0) <= 4096);
    }

    /// Once a frame is mid-flight, reserve the large chunk so a pipelined
    /// burst still buffers many frames per syscall.
    #[test]
    fn read_reserve_mid_frame_is_large() {
        assert_eq!(super::read_reserve(1), 256 * 1024);
    }

    /// A read lands on the capacity charged for it, the buffered bytes kept.
    #[test]
    fn a_read_lands_on_the_capacity_charged_for_it() {
        let mut buf = BytesMut::with_capacity(4096);
        buf.extend_from_slice(&vec![b'x'; 4096]);
        let _ = buf.split_to(10);
        let kept = buf.to_vec();
        let to = super::read_capacity(buf.len(), buf.capacity(), 1 << 30);
        super::grow_for_read(&mut buf, to);
        assert_eq!(buf.capacity(), to, "the buffer grew past what was charged");
        assert_eq!(&buf[..], &kept[..], "the buffered bytes were not kept");

        // Short of doubling, at the ceiling: where `Vec::reserve` would double.
        let k = 1024;
        let mut buf = BytesMut::with_capacity(300 * k);
        buf.extend_from_slice(&vec![b'y'; 298 * k]);
        let to = super::read_capacity(buf.len(), buf.capacity(), 400 * k);
        assert_eq!(to, 400 * k);
        super::grow_for_read(&mut buf, to);
        assert_eq!(
            buf.capacity(),
            to,
            "the buffer grew past the ceiling it was charged for"
        );
    }

    /// Room enough for a read is used before asking for more: near its
    /// ceiling a connection is not refused for a frame its buffer still holds.
    #[test]
    fn a_read_uses_the_room_it_has_before_asking_for_more() {
        let k = 1024;
        assert_eq!(super::read_capacity(300 * k, 400 * k, 512 * k), 400 * k);
        assert_eq!(
            super::read_capacity(0, 4096, 512 * k),
            4096,
            "an idle connection stays small"
        );
        assert_eq!(
            super::read_capacity(300 * k, 300 * k, 400 * k),
            400 * k,
            "growth stops at the ceiling"
        );
        assert!(
            super::read_capacity(400 * k, 400 * k, 400 * k) > 400 * k,
            "full at the ceiling: the frame does not fit"
        );
        let near = super::read_capacity(400 * k - 100, 400 * k, 400 * k);
        assert_eq!(
            near,
            400 * k,
            "the last bytes under the ceiling are read in place"
        );
    }

    /// A buffer grown to its ceiling is charged within the allowance, the
    /// charge's rounding to whole chunks included.
    #[test]
    fn a_buffer_at_its_ceiling_is_charged_within_the_allowance() {
        for allowance in [1u64 << 20, 2 << 20, 5_636_096, 130 << 20] {
            let ceiling = super::read_ceiling(allowance, 0);
            let charged = crate::ingress::charge_for(ceiling);
            assert!(
                charged <= allowance,
                "allowance {allowance}: {charged} charged at the ceiling"
            );
        }
    }

    /// A frame arriving in small reads is copied an amortised constant number
    /// of times, not once per read.
    #[test]
    fn a_frame_in_small_reads_is_copied_a_bounded_number_of_times() {
        let total = 1 << 20;
        let (mut len, mut capacity, mut copied) = (0usize, 4096usize, 0usize);
        while len < total {
            let to = super::read_capacity(len, capacity, 4 << 20);
            if to > capacity {
                copied += len;
                capacity = to;
            }
            len += 1024.min(capacity - len);
        }
        assert!(
            copied <= 2 * total,
            "{copied} bytes copied for a {total}-byte frame"
        );
    }

    /// The per-connection ceiling tracks the two caps it is built from - a
    /// silent bump of any constant must fail this test - and it admits a
    /// VMSET at the vector cap with payloads attached.
    #[test]
    fn max_conn_buffer_is_bounded_to_one_frame() {
        const { assert!(super::MAX_CONN_BUFFER <= 130 * 1024 * 1024) };
        const { assert!(super::MAX_CONN_BUFFER > super::MAX_VMSET_BYTES + 1024) };
    }

    /// A VMSET reply is one line per item, so the worst case is every item
    /// failing with the longest error each. That has to fit in what a
    /// connection will hold, or the reply that says which item failed is the
    /// thing that kills the connection.
    #[test]
    fn a_vmset_reply_of_nothing_but_errors_still_fits_a_connection() {
        // `-` + the message + CRLF per item.
        const WORST: usize = super::MAX_VMSET_ITEMS * (1 + super::MAX_VMSET_ERROR_LEN + 4 + 2);
        const { assert!(WORST < super::MAX_CONN_BUFFER) };
        assert_eq!(
            super::cap_item_error(&"x".repeat(super::MAX_VMSET_ERROR_LEN + 50)).len(),
            super::MAX_VMSET_ERROR_LEN + 3,
            "a long error is cut to the cap plus the ellipsis"
        );
        assert_eq!(super::cap_item_error("ERR short"), "ERR short");
        // A multi-byte character straddling the cut must not be halved.
        let wide = format!("{}e\u{301}", "x".repeat(super::MAX_VMSET_ERROR_LEN - 1));
        let cut = super::cap_item_error(&wide);
        assert!(
            std::str::from_utf8(cut.as_bytes()).is_ok(),
            "the cut landed inside a character"
        );
    }

    #[test]
    fn trim_idle_releases_a_drained_burst_buffer() {
        let mut buf = BytesMut::with_capacity(256 * 1024);
        super::trim_idle(&mut buf);
        assert!(buf.capacity() <= 4096, "capacity {}", buf.capacity());
    }

    #[test]
    fn trim_idle_keeps_a_mid_frame_buffer() {
        let mut buf = BytesMut::with_capacity(256 * 1024);
        buf.extend_from_slice(b"*");
        super::trim_idle(&mut buf);
        assert!(buf.capacity() >= 256 * 1024);
        assert_eq!(&buf[..], b"*");
    }

    #[tokio::test]
    async fn a_vmset_over_the_cap_is_refused_before_its_vectors_are_parsed() {
        // A RESP array may declare 1,048,576 elements, and VMSET reads them as
        // triples, so ONE command can carry ~349,525 items - each re-parsed
        // into a Vec<f32>. At 1024 dimensions that is 1.4 GB materialised
        // before admission sees anything, because the batch is built first and
        // fanned out after. The governor cannot refuse what it is never shown.
        //
        // The vectors here are deliberately INVALID. That is the discriminating
        // part: if the cap were checked after parsing, the answer would be a
        // parse error, and the test would pass while the batch had already been
        // walked.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = crate::shard::ShardSet::open(dir.path(), 1).unwrap();
        let mut args = vec![Bytes::from_static(b"v")];
        for id in 0..(MAX_VMSET_ITEMS + 1) {
            args.push(Bytes::from(id.to_string()));
            // Three bytes: not a multiple of four, so `parse_vector` refuses
            // it. "not a vector" would not do: it is TWELVE bytes and parses
            // cleanly as three floats, so the batch would be walked without
            // complaint and the test would prove nothing.
            args.push(Bytes::from_static(b"abc"));
            args.push(Bytes::new());
        }
        let Frame::Error(msg) = skeg_vmset(&args, &shards, TenantId::ZERO, None).await else {
            panic!("an oversized batch must be refused");
        };
        assert!(
            msg.contains(&MAX_VMSET_ITEMS.to_string()),
            "the refusal must name the cap: {msg}"
        );
        assert!(
            !msg.contains("multiple of 4"),
            "refused by parsing a vector, which means the batch was walked: {msg}"
        );
    }

    #[tokio::test]
    async fn a_vmset_under_the_item_cap_can_still_be_too_large() {
        // The item cap does not bound size: 4096 bulks of MAX_BULK_LEN each is
        // 2 TB on paper. Two items are enough to show the byte cap is a
        // separate gate, and they are well under the item cap so only the byte
        // one can refuse them.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = crate::shard::ShardSet::open(dir.path(), 1).unwrap();
        let big = Bytes::from(vec![0u8; MAX_VMSET_BYTES / 2 + 8]);
        let args = vec![
            Bytes::from_static(b"v"),
            Bytes::from_static(b"0"),
            big.clone(),
            Bytes::new(),
            Bytes::from_static(b"1"),
            big,
            Bytes::new(),
        ];
        let Frame::Error(msg) = skeg_vmset(&args, &shards, TenantId::ZERO, None).await else {
            panic!("an oversized batch must be refused");
        };
        assert!(
            msg.contains("vector bytes"),
            "refused for some other reason: {msg}"
        );
    }

    #[tokio::test]
    async fn stats_reports_the_memory_budget() {
        // A ceiling that is enforced and not readable leaves an operator to
        // find out from the refusals. The container gate says so directly: it
        // asks whether the engine SEES the limit, and a store that survives
        // without reporting one survived without knowing.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = crate::shard::ShardSet::open(dir.path(), 1).unwrap();
        let Frame::Bulk(body) = skeg_stats(&shards).await else {
            panic!("a bulk summary");
        };
        let text = String::from_utf8(body.to_vec()).unwrap();
        for line in [
            "skeg_memory_budget_state",
            "skeg_memory_reserved_bytes",
            "skeg_memory_reserve_bytes",
        ] {
            assert!(text.contains(line), "STATS says nothing about {line}");
        }
        // The state is named, not encoded as a number a reader has to decode.
        assert!(
            text.contains("state=\"known\"")
                || text.contains("state=\"unlimited\"")
                || text.contains("state=\"unknown\""),
            "the budget state is not one of the three: {text}"
        );
    }

    /// A slowloris gate reads ONE number out of a running server to decide
    /// whether a thousand idle connections cost megabytes or gigabytes. If
    /// STATS does not carry it, the gate has to infer the answer from the
    /// process RSS, which is every allocation in the engine at once.
    #[tokio::test]
    async fn stats_reports_the_ingress_budget() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = crate::shard::ShardSet::open(dir.path(), 1).unwrap();
        let ingress = test_ingress();
        // Held for the length of the assertions: the registry keeps the
        // source by Weak, so a budget nobody holds is a budget that has
        // correctly stopped reporting.
        let held = ingress.try_accept().expect("a floor");
        let Frame::Bulk(body) = skeg_stats(&shards).await else {
            panic!("a bulk summary");
        };
        let text = String::from_utf8(body.to_vec()).unwrap();
        for line in [
            "skeg_ingress_state",
            "skeg_ingress_cap_bytes",
            "skeg_ingress_held_bytes",
            "skeg_ingress_per_connection_max_bytes",
        ] {
            assert!(text.contains(line), "STATS says nothing about {line}");
        }
        // Three states, named, exactly as the governor's own gauge does it.
        assert!(
            text.contains("skeg_ingress_state{state=\"known\"}")
                || text.contains("skeg_ingress_state{state=\"default\"}")
                || text.contains("skeg_ingress_state{state=\"unreadable\"}"),
            "the ingress state is not one of the three: {text}"
        );
        // And the held figure is the live one, not a constant.
        assert!(
            text.contains(&format!(
                "skeg_ingress_held_bytes {}",
                crate::ingress::FLOOR_BYTES
            )),
            "the held figure did not follow the accepted connection: {text}"
        );
        drop(held);
    }

    /// The reply buffer is the other half of "one budget", and it was in no
    /// budget at all. A VMSET of 4096 failing items is about 1.03 MiB of
    /// reply, `BytesMut` never gives capacity back, and 1024 connections that
    /// each sent one such batch pin a gigabyte the governor cannot see.
    #[tokio::test]
    async fn a_reply_buffer_is_charged_and_given_back_after_the_flush() {
        let budget = test_ingress();
        let mut conn = budget.try_accept().expect("the floor");
        let mut out = BytesMut::with_capacity(4096);
        let mut sink: Vec<u8> = Vec::new();

        // The worst reply this server can build: one line per item, each the
        // longest error the item cap allows. `frame_upper_bound` sizes this
        // reservation from the `Frame` BEFORE `encode_frame` runs, so it
        // is taken from the frame's own content - not from `out`'s allocated
        // capacity, which `BytesMut`'s growth doubles past what it needs and
        // so routinely overshoots. That reservation comfortably fits this
        // connection's allowance (`test_ingress`'s per-connection ceiling is
        // several times the ~1.1 MiB this reply needs), so it succeeds.
        let reply = Frame::Array(
            (0..MAX_VMSET_ITEMS)
                .map(|_| Frame::Error("E".repeat(MAX_VMSET_ERROR_LEN)))
                .collect(),
        );
        let peak_bound = super::frame_upper_bound(&reply);
        assert!(
            flush_reply(
                &mut sink,
                &mut out,
                &reply,
                skeg_resp3::ProtoVersion::Resp3,
                &mut conn,
                4096,
            )
            .await
        );
        assert!(
            sink.len() > 1_000_000,
            "the reply was not the large one: {}",
            sink.len()
        );
        // The MEMORY is given back unconditionally: `out` is trimmed right
        // after the write regardless of what the budget could release.
        assert!(
            out.capacity() <= 4096,
            "the reply buffer was not given back: {} bytes still allocated",
            out.capacity()
        );
        // The BUDGET'S bookkeeping is chunk-granular (`shrink_to` only pops a
        // whole `CHUNK_BYTES`-rounded reservation, never a fraction of one),
        // so a connection that genuinely needed one large chunk does not
        // shrink back to the literal floor the moment its buffer empties -
        // that granularity is `ConnectionBudget`'s. What this checks is that
        // the charge is bounded to what was reserved for THIS reply and does
        // not silently grow further.
        assert!(
            conn.held_bytes() >= crate::ingress::FLOOR_BYTES,
            "held less than the floor a connection always keeps: {}",
            conn.held_bytes()
        );
        let expected_peak_charge = crate::ingress::charge_for(4096usize.saturating_add(peak_bound));
        assert_eq!(
            conn.held_bytes(),
            expected_peak_charge,
            "held does not match what this reply's own bound ({peak_bound}) should have \
             charged, chunk-rounded"
        );
        // And it does not creep further on a second, tiny reply: the charge
        // taken for the big one is the peak, not a floor a later flush
        // silently raises again.
        let held_after_first = conn.held_bytes();
        assert!(
            flush_reply(
                &mut sink,
                &mut out,
                &Frame::ok(),
                skeg_resp3::ProtoVersion::Resp3,
                &mut conn,
                4096,
            )
            .await
        );
        assert!(
            conn.held_bytes() <= held_after_first,
            "a tiny reply must not grow the charge past the big reply's peak: {} > {held_after_first}",
            conn.held_bytes()
        );
    }

    /// A reply is the answer to work that has already committed. When the
    /// class cannot cover its buffer the answer still goes out - withdrawing
    /// it would make a client retry a VMSET that has been applied - so the
    /// overshoot is COUNTED rather than turned into an error.
    #[tokio::test]
    async fn a_reply_too_large_for_the_class_is_still_delivered_and_counted() {
        let budget = tiny_ingress();
        let mut conn = budget.try_accept().expect("the floor");
        let mut out = BytesMut::with_capacity(4096);
        let mut sink: Vec<u8> = Vec::new();
        let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::IngressReplyOverBudget);

        let reply = Frame::Array(
            (0..MAX_VMSET_ITEMS)
                .map(|_| Frame::Error("E".repeat(MAX_VMSET_ERROR_LEN)))
                .collect(),
        );
        assert!(
            flush_reply(
                &mut sink,
                &mut out,
                &reply,
                skeg_resp3::ProtoVersion::Resp3,
                &mut conn,
                4096,
            )
            .await,
            "the reply must be written even when the class cannot cover it"
        );
        assert!(
            sink.len() > 1_000_000,
            "the reply was truncated: {}",
            sink.len()
        );
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::IngressReplyOverBudget) > before,
            "the budget was exceeded in silence"
        );
        assert!(
            out.capacity() <= 4096,
            "the buffer was not given back: {}",
            out.capacity()
        );
    }

    #[test]
    fn a_retryable_refusal_reaches_the_client_as_the_code() {
        // ERR in front of BACKPRESSURE tells a client not to retry something
        // it should retry. The refusal arrives typed now, so the code word is
        // derived from the classification rather than read off the front of a
        // string somebody remembered to write.
        let f = shard_error(
            &crate::shard::ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(
                crate::memory::MemoryRejected::NoHeadroom {
                    reserved: 1,
                    requested: 2,
                    usable: 1,
                },
            )),
            TenantId::ZERO,
        );
        let Frame::Error(s) = f else {
            panic!("an error frame");
        };
        assert!(s.starts_with("BACKPRESSURE "), "the code was buried: {s}");
    }

    /// The guard covers BOTH prose-carrying variants, not only `Storage`.
    ///
    /// Debug builds only: that is where the assertion exists, and a release
    /// test asserting a no-op would pass without proving anything.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a refusal reached the wire as prose")]
    fn a_code_word_typed_into_an_invalid_request_is_caught() {
        let _ = shard_error(
            &crate::shard::ShardError::InvalidRequest(
                "BACKPRESSURE this is a refusal wearing the wrong variant".to_owned(),
            ),
            TenantId::ZERO,
        );
    }

    #[test]
    fn a_permanent_refusal_reaches_the_client_as_a_plain_error() {
        // The other half of the same rule, and the reason the classification
        // has to be one decision: a permanent refusal dressed as backpressure
        // is a client that loops.
        let f = shard_error(
            &crate::shard::ShardError::Admission(crate::admission::AdmissionError::QuotaExceeded {
                tenant: 3,
                limit: 10,
            }),
            TenantId::ZERO,
        );
        let Frame::Error(s) = f else {
            panic!("an error frame");
        };
        assert!(
            s.starts_with("ERR "),
            "a quota does not clear on a retry: {s}"
        );
        assert!(s.contains("quota exceeded"), "{s}");
    }

    #[test]
    fn an_ordinary_error_still_gets_the_generic_code() {
        let f = shard_error(
            &crate::shard::ShardError::Storage("vindex 'x' not found".to_owned()),
            TenantId::ZERO,
        );
        let Frame::Error(s) = f else {
            panic!("an error frame");
        };
        assert!(
            s.starts_with("ERR "),
            "an error with no code of its own must get the generic one: {s}"
        );
        assert!(s.contains("vindex 'x' not found"), "{s}");
    }
    use super::{
        AUTH_FAIL_MAX, Command, TenantId, auth_clear, auth_is_blocked, auth_record_failure,
        is_pipelineable, scope_vindex_or_reject,
    };
    use bytes::Bytes;

    #[test]
    fn auth_throttle_blocks_after_max_failures_and_clears_on_success() {
        // Use a fixed, otherwise-unused IP so the process-global map is not
        // perturbed by (or perturbing) other tests.
        let ip = std::net::IpAddr::from([203, 0, 113, 7]);
        auth_clear(ip);
        assert!(!auth_is_blocked(ip));
        for _ in 0..AUTH_FAIL_MAX {
            auth_record_failure(ip);
        }
        assert!(auth_is_blocked(ip), "IP must be blocked after MAX failures");
        auth_clear(ip);
        assert!(
            !auth_is_blocked(ip),
            "successful login must clear the block"
        );
    }

    /// Path-traversal / cross-tenant guard: the index name flows into a
    /// filesystem path (`vindex-<name>`) and must never carry `..`, a path
    /// separator, or the `::` scope marker.
    #[test]
    fn vindex_name_rejects_traversal_and_scope_escape() {
        let t = TenantId::ZERO;
        for bad in [
            "../x",
            "../../tmp/x",
            "a/b",
            "a\\b",
            "..",
            ".",
            "",
            "victimhex::idx",
            "x\0y",
            "a b",
            "name.with/slash",
        ] {
            assert!(
                scope_vindex_or_reject(t, bad).is_err(),
                "must reject {bad:?}"
            );
        }
        for ok in ["myindex", "idx_1", "docs-v2", "a.b.c", "A9_-."] {
            assert!(scope_vindex_or_reject(t, ok).is_ok(), "must accept {ok:?}");
        }
    }

    /// Safety guard: order-dependent commands must NEVER be pipelined
    /// (concurrent dispatch would reorder their effects on a shared key -
    /// lost INCR updates, non-deterministic SET, stale read-after-write).
    /// The vector write path is keyed by distinct ids (upsert semantics) and
    /// VSEARCH is read-only, so those stay concurrent.
    #[test]
    fn only_order_independent_commands_are_pipelineable() {
        let k = || Bytes::from_static(b"k");
        // Must be barriers (serial): every scalar KV verb.
        for cmd in [
            Command::Get { key: k() },
            Command::Set {
                key: k(),
                value: k(),
            },
            Command::Del { keys: vec![k()] },
            Command::Exists { keys: vec![k()] },
            Command::Mget { keys: vec![k()] },
            Command::Mset {
                pairs: vec![(k(), k())],
            },
            Command::Incr { key: k() },
            Command::Decr { key: k() },
        ] {
            assert!(!is_pipelineable(&cmd), "{cmd:?} must be a serial barrier");
        }
        // Safe to pipeline.
        for cmd in [
            Command::SkegVset { args: vec![k()] },
            Command::SkegVmset { args: vec![k()] },
            Command::SkegVsearch { args: vec![k()] },
            Command::SkegVdel { args: vec![k()] },
            Command::Ping(None),
            Command::Echo(k()),
        ] {
            assert!(is_pipelineable(&cmd), "{cmd:?} should pipeline");
        }
    }

    /// Local deterministic tenant id from a string. Mirrors what the
    /// real tenant backend does (`xxh3_128` of the name) for tests that
    /// need stable ids without pulling in a full backend impl.
    fn tid_from_name(name: &str) -> TenantId {
        let h = xxhash_rust::xxh3::xxh3_128(name.as_bytes());
        TenantId::from_bytes(h.to_le_bytes())
    }

    use super::*;
    use tempfile::TempDir;

    /// The name limit is the scoped name's: an anonymous client has all of
    /// it, a tenant's client what its prefix leaves.
    #[test]
    fn a_vindex_name_is_limited_with_its_tenant_scope() {
        let max = crate::shard::MAX_VINDEX_NAME;
        let tenant = tid_from_name("t");
        let prefix = scoped_vindex_name(tenant, "").len();
        assert!(scope_vindex_or_reject(TenantId::ZERO, &"n".repeat(max)).is_ok());
        assert!(scope_vindex_or_reject(TenantId::ZERO, &"n".repeat(max + 1)).is_err());
        assert_eq!(
            scope_vindex_or_reject(tenant, &"n".repeat(max - prefix))
                .unwrap()
                .len(),
            max
        );
        let Err(Frame::Error(e)) = scope_vindex_or_reject(tenant, &"n".repeat(max - prefix + 1))
        else {
            panic!("a scoped name past the limit was accepted")
        };
        assert!(e.contains(&format!("at most {}", max - prefix)), "{e}");
    }

    #[test]
    fn anon_cannot_forge_tenant_scope_via_double_colon() {
        // The whole cross-tenant guard: an anonymous (ZERO) connection must not
        // be able to smuggle another tenant's `<hex>::` prefix into a name.
        let victim = tid_from_name("victim");
        let forged = format!("{victim}::secret"); // what an attacker would type
        assert!(
            scope_vindex_or_reject(TenantId::ZERO, &forged).is_err(),
            "anon must be rejected when the name contains '::'"
        );
        // A plain anon name is accepted unchanged...
        assert_eq!(
            scope_vindex_or_reject(TenantId::ZERO, "idx").unwrap(),
            "idx"
        );
        // ...and an authenticated tenant's own name gets its real prefix, which
        // can never collide with an accepted anon name (those have no '::').
        assert_eq!(
            scope_vindex_or_reject(victim, "idx").unwrap(),
            format!("{victim}::idx")
        );
        // A tenant also cannot inject a second scope.
        assert!(scope_vindex_or_reject(victim, "a::b").is_err());
    }

    fn args(parts: &[&str]) -> Vec<Bytes> {
        parts
            .iter()
            .map(|s| Bytes::copy_from_slice(s.as_bytes()))
            .collect()
    }

    #[test]
    fn command_cost_vsearch_sums_k_and_l_search() {
        // SKEG.VSEARCH idx k=10 l_search=128 vec -> 138 credits.
        let cmd = Command::SkegVsearch {
            args: args(&["idx", "10", "128", "vec"]),
        };
        assert_eq!(command_cost(&cmd), 138);
    }

    #[test]
    fn command_cost_kv_is_one() {
        let cmd = Command::Get {
            key: Bytes::from_static(b"k"),
        };
        assert_eq!(command_cost(&cmd), 1);
    }

    #[test]
    fn command_kind_classifies_for_rbac() {
        let cases = [
            (
                Command::Get {
                    key: Bytes::from_static(b"k"),
                },
                CommandKind::KvRead,
            ),
            (
                Command::Set {
                    key: Bytes::from_static(b"k"),
                    value: Bytes::from_static(b"v"),
                },
                CommandKind::KvWrite,
            ),
            (
                Command::SkegVsearch {
                    args: args(&["i", "1", "1", "v"]),
                },
                CommandKind::VectorRead,
            ),
            (
                Command::SkegVset {
                    args: args(&["i", "1", "v"]),
                },
                CommandKind::VectorWrite,
            ),
            (
                Command::SkegVindexCreate {
                    args: args(&["i", "4", "1", "1"]),
                },
                CommandKind::VindexCreate,
            ),
            (
                Command::SkegVindexAlter {
                    args: args(&["i", "L", "50"]),
                },
                CommandKind::VindexAlter,
            ),
            (
                Command::SkegVindexDrop { args: args(&["i"]) },
                CommandKind::VindexDrop,
            ),
            (
                Command::SkegQosSet { args: args(&["t"]) },
                CommandKind::Admin,
            ),
            // A subject erase is the caller acting on its own data: a KV write,
            // not admin. The two store-wide / cross-tenant ops ARE admin - a
            // misclassification here would let a tenant erase or reclaim across
            // the whole store.
            (
                Command::SkegSubjectErase {
                    args: args(&["subj/"]),
                },
                CommandKind::KvWrite,
            ),
            (
                Command::SkegTenantErase { args: args(&["t"]) },
                CommandKind::Admin,
            ),
            (
                Command::SkegTenantDelete { args: args(&["t"]) },
                CommandKind::Admin,
            ),
            (Command::SkegReclaim, CommandKind::Admin),
            (Command::Ping(None), CommandKind::Meta),
        ];
        for (cmd, want) in cases {
            assert_eq!(command_kind(&cmd), want, "misclassified {cmd:?}");
        }
    }

    #[test]
    fn command_cost_erasure_charges_a_premium() {
        // These walk the whole keyspace / rewrite segments, so the admission
        // gate must see a cost far above the flat-1 default.
        assert_eq!(
            command_cost(&Command::SkegSubjectErase {
                args: args(&["s/"]),
            }),
            100
        );
        assert_eq!(
            command_cost(&Command::SkegTenantErase { args: args(&["t"]) }),
            100
        );
        assert_eq!(command_cost(&Command::SkegReclaim), 1000);
    }

    /// A backend that records every `Admission.op` it sees and refuses
    /// `VindexDrop` - the minimal per-command RBAC the new seam enables.
    struct RbacBackend {
        seen: std::sync::Mutex<Vec<CommandKind>>,
    }

    impl TenantBackend for RbacBackend {
        fn verify_login(&self, _user: &str, _password: &[u8]) -> Option<TenantId> {
            None
        }
        fn has_tenant(&self, _id: TenantId) -> bool {
            false
        }
        fn admit(&self, a: Admission) -> Result<crate::AdmitGuard, crate::AdmitRejected> {
            self.seen.lock().unwrap().push(a.op);
            if a.op == CommandKind::VindexDrop {
                return Err(crate::AdmitRejected {
                    message: "FORBIDDEN drop denied".into(),
                });
            }
            Ok(crate::AdmitGuard::allow())
        }
    }

    #[tokio::test]
    async fn admit_refuses_command_by_kind() {
        let (_dir, shards) = fresh_shards().await;
        let concrete = std::sync::Arc::new(RbacBackend {
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let backend: std::sync::Arc<dyn TenantBackend> = concrete.clone();
        let mut state = ConnectionState::new(0);
        let mut tenant = tid_from_name("t");
        let mut authed = false;

        // VINDEX.DROP is refused at the gate, by op, before touching the shard.
        let f = dispatch_command(
            Command::SkegVindexDrop {
                args: args(&["idx"]),
            },
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("FORBIDDEN")),
            "VINDEX.DROP must be refused by the gate, got {f:?}"
        );

        // GET passes the gate (it may then fail on a missing key, but never with
        // the admit rejection).
        let f = dispatch_command(
            Command::Get {
                key: Bytes::from_static(b"k"),
            },
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            !matches!(&f, Frame::Error(e) if e.contains("FORBIDDEN")),
            "GET must pass the gate, got {f:?}"
        );

        let seen = concrete.seen.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![CommandKind::VindexDrop, CommandKind::KvRead],
            "admit must see each command's classified op"
        );
    }

    #[tokio::test]
    async fn erasure_verbs_enforce_their_privilege_boundary() {
        let (_dir, shards) = fresh_shards().await;
        // A backend whose is_admin default is false: every caller is a plain
        // tenant, none an admin.
        let backend: std::sync::Arc<dyn TenantBackend> = std::sync::Arc::new(RbacBackend {
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let mut state = ConnectionState::new(0);

        // RECLAIM from a non-admin tenant: refused.
        let mut tenant = tid_from_name("t");
        let mut authed = false;
        let f = dispatch_command(
            Command::SkegReclaim,
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e == "ERR [DENIED] admin privileges required"),
            "RECLAIM must require admin, got {f:?}"
        );

        // TENANT.ERASE from a non-admin tenant: refused.
        let f = dispatch_command(
            Command::SkegTenantErase { args: args(&["t"]) },
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("admin privileges required")),
            "TENANT.ERASE must require admin, got {f:?}"
        );

        // TENANT.DELETE from a non-admin tenant: refused (before any erase).
        let f = dispatch_command(
            Command::SkegTenantDelete { args: args(&["t"]) },
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("admin privileges required")),
            "TENANT.DELETE must require admin, got {f:?}"
        );

        // SUBJECT.ERASE from the anonymous tenant (id 0): refused, because its
        // keys are unscoped and a prefix sweep cannot be confined to it.
        let mut anon = TenantId::ZERO;
        let f = dispatch_command(
            Command::SkegSubjectErase {
                args: args(&["subj/"]),
            },
            &mut state,
            &mut anon,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("authenticated tenant")),
            "SUBJECT.ERASE must refuse the anonymous tenant, got {f:?}"
        );
    }

    #[tokio::test]
    async fn vindex_create_defaults_to_tq2_tier() {
        // A disk VINDEX.CREATE with the kind omitted (3 args) must default to a
        // sub-int8 tier (tq2). Verified behaviorally: same data, the default
        // index is leaner in RAM than an explicit int8 one.
        let (_dir, shards) = fresh_shards().await;
        let mut state = ConnectionState::new(0);
        let mut tenant = TenantId::ZERO;

        let mut authed = false;
        let dim = 64usize;
        let n = 2000u64;

        for (name, create_args) in [
            ("def", args(&["def", "64", "disk"])), // 3 args -> kind defaults to tq2
            ("i8", args(&["i8", "64", "int8", "disk"])), // 4 args -> explicit int8
        ] {
            let f = dispatch_command(
                Command::SkegVindexCreate { args: create_args },
                &mut state,
                &mut tenant,
                &mut authed,
                &shards,
                None,
                Peer::UNKNOWN,
                None,
            )
            .await;
            assert!(!matches!(f, Frame::Error(_)), "create {name} failed: {f:?}");
            for id in 1..=n {
                let mut v = vec![0f32; dim];
                v[0] = id as f32;
                v[1 + (id as usize % (dim - 1))] = 1.0;
                shards.vset(name, id, v, 0, None, None).await.unwrap();
            }
            shards.vindex_consolidate(name).await.unwrap();
        }

        let stats = shards.control_handle().open_indices().await.unwrap();
        let rb = |idx: &str| {
            stats
                .iter()
                .filter(|s| s.index == idx)
                .map(|s| s.resident_bytes)
                .sum::<usize>()
        };
        assert!(
            rb("def") < rb("i8"),
            "default tier must be leaner than int8: def={} i8={}",
            rb("def"),
            rb("i8")
        );
    }

    #[tokio::test]
    async fn vindex_create_tq1_bad_dim_errors_not_panics() {
        let (_dir, shards) = fresh_shards().await;
        let t = TenantId::ZERO;
        // 100 % 8 != 0: tq1 cannot pack it. Must be a clean error, and reaching
        // the next line at all proves the server did not panic.
        let bad = skeg_vindex_create(&args(&["bad", "100", "tq1", "disk"]), &shards, t).await;
        assert!(matches!(bad, Frame::Error(_)));
        // An 8-aligned dim is accepted.
        let ok = skeg_vindex_create(&args(&["good", "128", "tq1", "disk"]), &shards, t).await;
        assert!(matches!(ok, Frame::Simple(ref s) if s == "OK"));
    }

    /// The map as `SKEG.VINDEX.INFO` returns it, keyed by field name, for
    /// assertions that name what they read.
    fn info_map(frame: &Frame) -> std::collections::BTreeMap<String, Frame> {
        let Frame::Map(pairs) = frame else {
            panic!("VINDEX.INFO must answer with a RESP3 map, got {frame:?}");
        };
        pairs
            .iter()
            .map(|(k, v)| {
                let Frame::Simple(key) = k else {
                    panic!("map keys are simple strings, got {k:?}");
                };
                (key.clone(), v.clone())
            })
            .collect()
    }

    fn int(frame: &Frame) -> i64 {
        let Frame::Integer(n) = frame else {
            panic!("expected an integer, got {frame:?}");
        };
        *n
    }

    fn text(frame: &Frame) -> String {
        match frame {
            Frame::Simple(s) => s.clone(),
            Frame::Bulk(b) => String::from_utf8_lossy(b).into_owned(),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn vindex_info_reports_every_field_of_the_effective_configuration() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        let created =
            skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        assert!(matches!(created, Frame::Simple(ref s) if s == "OK"));
        for (id, payload) in [
            (1, "lang=en topic=db"),
            (2, "lang=it topic=db"),
            (3, "lang=en"),
        ] {
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::from(payload),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        }

        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&info["dim"]), 4);
        assert_eq!(text(&info["kind"]), "tq2");
        assert_eq!(text(&info["backend"]), "disk");
        assert!(
            int(&info["r"]) > 0,
            "r is the graph's max degree: {:?}",
            info["r"]
        );
        assert!(
            int(&info["l"]) > 0,
            "l is the search list length: {:?}",
            info["l"]
        );
        assert_eq!(int(&info["count"]), 3);
        assert!(int(&info["bytes_disk"]) > 0, "the index has files on disk");
        assert!(
            int(&info["bytes_ram"]) > 0,
            "the index holds something in RAM"
        );
        let created_at = int(&info["created_at"]);
        assert!(
            created_at >= before && created_at <= before + 60_000,
            "created_at is unix milliseconds of this create: {created_at} vs {before}"
        );
        assert!(
            matches!(info["base_written_at"], Frame::Null | Frame::Integer(_)),
            "base_written_at is a unix millisecond or null while the base holds no rows: {:?}",
            info["base_written_at"]
        );
        assert_eq!(
            info["dirty"],
            Frame::Boolean(true),
            "three rows sit in the delta, unflushed: the index is dirty"
        );
        // payload_fields: what a bounded read-side sample observed, and over
        // how many rows. No count is extrapolated from it.
        assert_eq!(int(&info["rows_considered"]), 3);
        assert_eq!(info["sample_coverage"], Frame::Double(1.0));
        let fields = info_map(&info["payload_fields"]);
        assert_eq!(fields.len(), 2, "lang and topic were observed: {fields:?}");
        let lang = info_map(&fields["lang"]);
        assert_eq!(int(&lang["observed_distinct"]), 2);
        assert_eq!(int(&lang["payload_rows"]), 3);
        assert!(!lang.contains_key("truncated"));
        assert_eq!(int(&info_map(&fields["topic"])["observed_distinct"]), 1);
    }

    /// Create `docs` and write `n` rows with a payload `lang=<id mod 2>`.
    ///
    /// `backend == "flat"` goes straight to `ShardSet::vindex_create`: flat
    /// is Rust-internal only now (`SKEG.VINDEX.CREATE` refuses it over the
    /// wire), and several fixtures here still need one to exercise
    /// flat-specific `INFO`/`EXPLAIN` output.
    async fn docs_with_rows(shards: &ShardSet, n: u64, backend: &str) {
        let tenant = TenantId::ZERO;
        if backend == "flat" {
            shards
                .vindex_create("docs", 4, DEFAULT_KIND_TQ2, 0)
                .await
                .unwrap();
        } else {
            let created =
                skeg_vindex_create(&args(&["docs", "4", "tq2", backend]), shards, tenant).await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{created:?}"
            );
        }
        for id in 1..=n {
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.5, 0.25, id as f32]),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::from(format!("lang={}", id % 2)),
                ],
                shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        }
    }

    #[tokio::test]
    async fn vindex_info_samples_a_bounded_number_of_rows_and_says_so() {
        let (_dir, shards) = fresh_shards().await;
        docs_with_rows(&shards, 300, "disk").await;
        let info = info_map(&skeg_vindex_info(b"docs", &shards, TenantId::ZERO).await);
        assert_eq!(int(&info["count"]), 300);
        assert_eq!(
            int(&info["rows_considered"]),
            64,
            "the sample is the bound, not the index"
        );
        let Frame::Double(coverage) = info["sample_coverage"] else {
            panic!("coverage is a double: {:?}", info["sample_coverage"]);
        };
        assert!(
            (coverage - 64.0 / 300.0).abs() < 1e-9,
            "coverage {coverage}"
        );
        let lang = info_map(&info_map(&info["payload_fields"])["lang"]);
        assert_eq!(
            int(&lang["observed_distinct"]),
            2,
            "two values, and no scaling to 300"
        );
        assert_eq!(int(&lang["payload_rows"]), 64);
    }

    #[tokio::test]
    async fn vindex_info_on_a_flat_index_has_no_graph_and_nothing_on_disk() {
        let (_dir, shards) = fresh_shards().await;
        docs_with_rows(&shards, 5, "flat").await;
        let info = info_map(&skeg_vindex_info(b"docs", &shards, TenantId::ZERO).await);
        assert_eq!(text(&info["backend"]), "flat");
        assert_eq!(int(&info["r"]), 0);
        assert_eq!(int(&info["l"]), 0);
        assert_eq!(
            int(&info["bytes_disk"]),
            0,
            "a flat index has no directory: nothing on disk"
        );
        assert_eq!(info["base_written_at"], Frame::Null);
        assert_eq!(int(&info["count"]), 5);
        assert_eq!(int(&info["rows_considered"]), 5);
        assert!(
            matches!(info["incarnation"], Frame::Bulk(_)),
            "identity is the index's, not the graph's: {:?}",
            info["incarnation"]
        );
    }

    #[tokio::test]
    async fn vindex_info_says_what_the_ram_is_made_of() {
        for backend in ["flat", "disk"] {
            let (_dir, shards) = fresh_shards().await;
            docs_with_rows(&shards, 40, backend).await;
            let written = info_map(&skeg_vindex_info(b"docs", &shards, TenantId::ZERO).await);
            shards.vindex_consolidate("docs").await.unwrap();
            let built = info_map(&skeg_vindex_info(b"docs", &shards, TenantId::ZERO).await);
            for info in [&written, &built] {
                let parts = [
                    "vectors", "graph", "codes", "ids", "writes", "router", "payload",
                ];
                let sum: i64 = parts
                    .iter()
                    .map(|part| int(&info[&format!("bytes_ram_{part}")]))
                    .sum();
                assert_eq!(sum, int(&info["bytes_ram"]), "{backend}");
            }
            assert!(int(&built["bytes_ram_ids"]) > 0, "{backend}");
            let dim = int(&built["dim"]);
            let rows = 40 * dim * 4;
            if backend == "flat" {
                assert_eq!(int(&written["bytes_ram_vectors"]), rows);
                assert_eq!(int(&written["bytes_ram_graph"]), 0);
            } else {
                assert_eq!(int(&built["bytes_ram_vectors"]), 0);
                assert!(int(&written["bytes_ram_writes"]) >= rows);
                assert!(
                    int(&built["bytes_ram_writes"]) <= int(&written["bytes_ram_writes"]) - rows
                );
                assert!(int(&built["bytes_ram_graph"]) > 0);
                assert!(int(&built["bytes_ram_codes"]) > 0);
            }
        }
    }

    #[tokio::test]
    async fn vindex_info_survives_a_restart_and_an_evict() {
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        let before = {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            docs_with_rows(&shards, 20, "disk").await;
            info_map(&skeg_vindex_info(b"docs", &shards, tenant).await)
        };
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let after = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        for k in [
            "dim",
            "kind",
            "backend",
            "r",
            "l",
            "count",
            "created_at",
            "rows_considered",
        ] {
            assert_eq!(before[k], after[k], "{k} differs across a restart");
        }
        assert!(
            shards.control_handle().evict(0, "docs").await.unwrap(),
            "the index was resident"
        );
        let evicted = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(
            after["count"], evicted["count"],
            "INFO reopens an evicted index"
        );
        assert_eq!(after["created_at"], evicted["created_at"]);
    }

    /// The incarnation as INFO renders it, or `None` when the field is null.
    fn incarnation_of(frame: &Frame) -> Option<String> {
        match &info_map(frame)["incarnation"] {
            Frame::Null => None,
            Frame::Bulk(bytes) => Some(String::from_utf8(bytes.to_vec()).expect("hex is UTF-8")),
            other => panic!("incarnation must be a bulk string or null, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn vindex_info_incarnation_is_one_token_the_index_keeps_for_its_whole_life() {
        // The token answers "is this the same index I saw before". Everything
        // that happens TO an index - rows folded, files rewritten, the process
        // restarted, the index evicted and reopened - leaves it the same index,
        // so all of it must leave the token alone. `created_at` cannot carry
        // this: it is milliseconds, and two creations can share one.
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        let minted = {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            docs_with_rows(&shards, 20, "disk").await;
            let minted = incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await)
                .expect("a created index names its incarnation");
            assert_eq!(minted.len(), 32, "32 hex digits: {minted}");
            assert!(
                minted
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "lowercase hex only: {minted}"
            );

            assert!(
                shards.vindex_flush_scoped("docs").await.unwrap(),
                "the twenty rows were flushed into a run"
            );
            assert_eq!(
                incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await),
                Some(minted.clone()),
                "a flush moves rows, not identity"
            );

            let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
            assert!(
                matches!(folded, Frame::Simple(ref s) if s == "OK"),
                "{folded:?}"
            );
            assert_eq!(
                incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await),
                Some(minted.clone()),
                "a consolidate rewrites the base, not identity"
            );

            // The closest an internal operation comes to re-creating the
            // index: every shard's copy is rewritten and rows cross between
            // them. The blob keys carry the incarnation, so one that moved
            // here would leave the rows unreachable under the new one.
            let moved = shards
                .reshard("docs", 0.25, 10, 0)
                .await
                .expect("the rows route");
            assert!(moved > 0, "a reshard that moved nothing proves nothing");
            assert_eq!(
                incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await),
                Some(minted.clone()),
                "a reshard moves rows, not identity"
            );
            minted
        };

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await),
            Some(minted.clone()),
            "the incarnation is persisted, not held in memory"
        );
        assert!(
            shards.control_handle().evict(0, "docs").await.unwrap(),
            "the index was resident"
        );
        assert_eq!(
            incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await),
            Some(minted),
            "an evicted index reopens as itself"
        );
    }

    #[tokio::test]
    async fn vindex_info_incarnation_differs_after_a_recreate_with_the_same_configuration() {
        // The case the token exists for: same name, same dim, same kind, same
        // backend - and a different index, whose rows are gone. A client
        // holding anything derived from the old one has to be able to see that
        // from the answer, and `created_at` in milliseconds cannot promise it.
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        docs_with_rows(&shards, 5, "disk").await;
        let first = incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await).unwrap();

        let dropped = skeg_vindex_drop(&args(&["docs"]), &shards, tenant).await;
        assert!(
            matches!(dropped, Frame::Simple(ref s) if s == "OK"),
            "{dropped:?}"
        );
        docs_with_rows(&shards, 5, "disk").await;
        let second = incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await).unwrap();

        assert_ne!(
            first, second,
            "a dropped and recreated index is not the one that was dropped"
        );
    }

    #[tokio::test]
    async fn vindex_info_incarnation_is_one_value_for_the_whole_index() {
        // Every shard holds the index under one incarnation, and INFO speaks
        // for the index and not for a shard. The merge already refuses copies
        // that disagree - `vindex_info_merge_refuses_a_divergent_configuration`
        // pins that - so what is left to say here is that the answer for a
        // multi-shard index is a single token, not a shard's own.
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        docs_with_rows(&shards, 40, "disk").await;
        let token = incarnation_of(&skeg_vindex_info(b"docs", &shards, tenant).await)
            .expect("a created index names its incarnation");
        let row = shards
            .vindex_info_scoped("docs")
            .await
            .unwrap()
            .expect("the index is there");
        assert_eq!(
            token,
            format!("{:032x}", row.generation),
            "the token is the generation every shard agreed on"
        );
    }

    #[tokio::test]
    async fn vindex_info_incarnation_is_null_for_an_index_from_before_generations() {
        // A registry written before generations existed records none, and one
        // cannot be invented: an index whose blobs are keyed the old way is not
        // a new incarnation of anything. `null` says "this index cannot tell
        // you", which a client can act on; a fabricated token could not.
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        {
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            docs_with_rows(&shards, 20, "disk").await;
            let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
            assert!(
                matches!(folded, Frame::Simple(ref s) if s == "OK"),
                "{folded:?}"
            );
        }
        crate::shard::write_legacy_registry_named(&dir.path().join("shard-0"), "docs", 4);
        // A writable open refuses such a store; it is read read-only.
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            1,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            0,
        )
        .unwrap();
        let info = skeg_vindex_info(b"docs", &shards, tenant).await;
        assert_eq!(
            incarnation_of(&info),
            None,
            "an index from before generations names no incarnation"
        );
        assert_eq!(
            info_map(&info)["created_at"],
            Frame::Null,
            "and dates nothing either"
        );
    }

    #[tokio::test]
    async fn vindex_info_fails_closed_when_one_shard_cannot_open_the_index() {
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        docs_with_rows(&shards, 20, "disk").await;
        assert!(shards.control_handle().evict(0, "docs").await.unwrap());
        // Corrupt shard 0's base graph so the reopen fails; shard 1 is fine.
        let graphs: Vec<_> = walkdir(&dir.path().join("shard-0").join("vindex-docs"))
            .into_iter()
            .filter(|p| p.file_name().is_some_and(|f| f == "graph.vmn"))
            .collect();
        assert!(!graphs.is_empty(), "shard 0 has a graph to corrupt");
        for g in &graphs {
            std::fs::write(g, b"not a graph").unwrap();
        }
        let reply = skeg_vindex_info(b"docs", &shards, tenant).await;
        let Frame::Error(message) = reply else {
            panic!("a shard that cannot open the index must fail INFO closed, got {reply:?}");
        };
        // Fail-closed, typed, and sanitized: the shard and the I/O error are
        // in the log at the source, not on the wire.
        assert_eq!(
            message,
            "ERR [INDEX_FAULT] storage error: vindex 'docs' is registered but cannot be opened"
        );
    }

    fn walkdir(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    out.extend(walkdir(&p));
                } else {
                    out.push(p);
                }
            }
        }
        out
    }

    #[tokio::test]
    async fn vindex_info_keeps_base_written_at_across_a_flush() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        docs_with_rows(&shards, 10, "disk").await;
        let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
        assert!(matches!(folded, Frame::Simple(ref s) if s == "OK"));
        let stamp =
            info_map(&skeg_vindex_info(b"docs", &shards, tenant).await)["base_written_at"].clone();
        assert!(matches!(stamp, Frame::Integer(ms) if ms > 0));
        // A second's worth of clock so a rewrite would be visible, then rows
        // and a flush: a run's graph is written, the base's is not.
        std::thread::sleep(std::time::Duration::from_millis(1_100));
        for id in 100..110u64 {
            skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[0.0, 1.0, 0.0, id as f32]),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
        }
        let flushed = shards.vindex_flush_scoped("docs").await;
        assert!(flushed.unwrap(), "the ten rows were flushed into a run");
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(
            info["base_written_at"], stamp,
            "a flush is not a consolidate"
        );
        assert_eq!(info["dirty"], Frame::Boolean(true), "the run is not folded");
    }

    /// `IFNOTEXISTS` answers "same index" or "different, here is the field".
    /// Persistence is one of those fields. Today backend implies it - the two
    /// pairings that exist are flat+ephemeral and disk+durable - so a check
    /// on backend alone happens to be equivalent, and that equivalence is
    /// exactly what a durable flat index removes. Checked here directly,
    /// because the wire cannot yet spell the pair that would catch it: the
    /// day it can, this is already right instead of silently handing back an
    /// ephemeral index to a caller who asked for a durable one.
    #[test]
    fn if_not_exists_refuses_an_index_whose_persistence_differs() {
        let spec = VindexCreateSpec {
            raw_name: "docs".into(),
            dim: 8,
            kind: 2,
            backend: 0,
            persistence: crate::shard::Persistence::Durable,
            l_search: None,
            space: Space::default(),
            graph: None,
            base: IndexSettings::builtin().base(None).unwrap(),
            if_not_exists: true,
        };
        let existing = crate::shard::VindexInfoRow {
            persistence: crate::shard::Persistence::Ephemeral,
            dim: 8,
            kind: 2,
            backend: 0,
            r: 0,
            l: 0,
            generation: 1,
            contract: None,
            count: 0,
            delta: 0,
            runs: 0,
            tombs: 0,
            base: 0,
            bytes_disk: None,
            bytes_ram: 0,
            ram: crate::shard::RamParts::default(),
            bytes_mapped: 0,
            graph_heap: 0,
            graph_mapped: 0,
            codes_heap: 0,
            codes_mapped: 0,
            query_cache_heap: 0,
            query_cache_budget: 0,
            created_ms: 5,
            base_written_ms: 0,
            dirty: false,
            rows_considered: 0,
            payload_rows: 0,
            sample_incomplete: false,
            fields: vec![],
            fields_truncated: false,
        };
        let Frame::Error(msg) = same_or_divergent(&spec, &existing) else {
            panic!("an index that does not survive a restart is not the durable one asked for");
        };
        assert!(
            msg.contains("persistence") && msg.contains("durable") && msg.contains("ephemeral"),
            "the refusal must name the field and both sides, got: {msg}"
        );
    }

    #[test]
    fn if_not_exists_refuses_an_index_whose_graph_differs() {
        let tq2 = QuantKind::TurboQuant { bits: 2 };
        let spec = VindexCreateSpec {
            raw_name: "docs".into(),
            dim: 8,
            kind: tq2.to_wire().unwrap(),
            backend: 1,
            persistence: crate::shard::Persistence::Durable,
            l_search: None,
            space: Space::default(),
            graph: None,
            base: IndexSettings::builtin().base(None).unwrap(),
            if_not_exists: true,
        };
        let mut existing = crate::shard::VindexInfoRow {
            persistence: crate::shard::Persistence::Durable,
            dim: 8,
            kind: tq2.to_wire().unwrap(),
            backend: 1,
            r: 64,
            l: crate::shard::VAMANA_L_SEARCH as u32,
            generation: 1,
            contract: Some(IndexContract::legacy_cosine(
                tq2,
                crate::shard::VAMANA_L_SEARCH as u32,
            )),
            count: 0,
            delta: 0,
            runs: 0,
            tombs: 0,
            base: 0,
            dirty: false,
            bytes_disk: None,
            bytes_ram: 0,
            ram: crate::shard::RamParts::default(),
            bytes_mapped: 0,
            graph_heap: 0,
            graph_mapped: 0,
            codes_heap: 0,
            codes_mapped: 0,
            query_cache_heap: 0,
            query_cache_budget: 0,
            created_ms: 0,
            base_written_ms: 0,
            rows_considered: 0,
            payload_rows: 0,
            sample_incomplete: false,
            fields: Vec::new(),
            fields_truncated: false,
        };
        let Frame::Error(message) = same_or_divergent(&spec, &existing) else {
            panic!("a graph that differs must be refused");
        };
        assert!(message.contains("different graph"), "{message}");
        existing.contract = None;
        let spec = VindexCreateSpec {
            graph: Some((GraphKind::Vamana, Space::default())),
            ..spec
        };
        assert!(matches!(
            same_or_divergent(&spec, &existing),
            Frame::Error(_)
        ));
    }

    #[test]
    fn vindex_info_merge_refuses_a_divergent_configuration() {
        let row = |dim: u32, generation: u128| crate::shard::VindexInfoRow {
            persistence: crate::shard::Persistence::Durable,
            dim,
            kind: 2,
            backend: 1,
            r: 64,
            l: 100,
            generation,
            contract: Some(IndexContract::legacy_cosine(
                QuantKind::TurboQuant { bits: 2 },
                100,
            )),
            count: 1,
            delta: 0,
            runs: 0,
            tombs: 0,
            base: 1,
            bytes_disk: Some(10),
            bytes_ram: 10,
            ram: crate::shard::RamParts::default(),
            bytes_mapped: 0,
            graph_heap: 0,
            graph_mapped: 0,
            codes_heap: 0,
            codes_mapped: 0,
            query_cache_heap: 0,
            query_cache_budget: 0,
            created_ms: 5,
            base_written_ms: 0,
            dirty: false,
            rows_considered: 1,
            payload_rows: 1,
            sample_incomplete: false,
            fields: vec![("lang".into(), vec!["en".into()], false)],
            fields_truncated: false,
        };
        let err = ShardSet::merge_info("i", vec![(0, row(4, 7)), (1, row(8, 7))]).unwrap_err();
        assert!(
            matches!(err, crate::shard::ShardError::IndexInconsistent { .. }),
            "{err}"
        );
        let err = ShardSet::merge_info("i", vec![(0, row(4, 7)), (1, row(4, 9))]).unwrap_err();
        assert!(
            matches!(err, crate::shard::ShardError::IndexInconsistent { .. }),
            "{err}"
        );
        let mut other_contract = row(4, 7);
        if let Some(c) = other_contract.contract.as_mut() {
            c.rerank.mult += 1;
        }
        let err = ShardSet::merge_info("i", vec![(0, row(4, 7)), (1, other_contract)]).unwrap_err();
        assert!(
            matches!(err, crate::shard::ShardError::IndexInconsistent { .. }),
            "{err}"
        );
        // Same configuration: sums, and a value seen on both shards once.
        let mut b = row(4, 7);
        b.fields = vec![("lang".into(), vec!["en".into(), "it".into()], false)];
        b.bytes_disk = None;
        let merged = ShardSet::merge_info("i", vec![(0, row(4, 7)), (1, b)])
            .unwrap()
            .unwrap();
        assert_eq!(merged.count, 2);
        assert_eq!(
            merged.bytes_disk, None,
            "one unknown makes the total unknown"
        );
        assert_eq!(
            merged.fields,
            vec![("lang".into(), vec!["en".into(), "it".into()], false)]
        );
        // The caps are one INFO's, not one shard's: two shards each within
        // them can add up past them, and the union is capped and says so.
        let wide = |from: usize| {
            let mut r = row(4, 7);
            r.fields = (from..from + 40)
                .map(|i| {
                    (
                        format!("f{i}"),
                        (0..200).map(|v| format!("{from}-{v}")).collect(),
                        false,
                    )
                })
                .collect();
            r
        };
        let merged = ShardSet::merge_info("i", vec![(0, wide(0)), (1, wide(40))])
            .unwrap()
            .unwrap();
        assert_eq!(merged.fields.len(), 64, "80 fields observed, 64 listed");
        assert!(
            merged.fields_truncated,
            "and the list says it is not complete"
        );
        let capped = |f: &str| merged.fields.iter().find(|(n, _, _)| n == f).unwrap();
        assert_eq!(
            capped("f0").1.len(),
            200,
            "one shard's 200 values are under the cap"
        );
        // A field both shards saw, with disjoint values: 400 observed, 256 kept.
        let both = |from: usize| {
            let mut r = row(4, 7);
            r.fields = vec![(
                "lang".into(),
                (0..200).map(|v| format!("{from}-{v}")).collect(),
                false,
            )];
            r
        };
        let merged = ShardSet::merge_info("i", vec![(0, both(0)), (1, both(1))])
            .unwrap()
            .unwrap();
        let lang = &merged.fields[0];
        assert_eq!(lang.1.len(), 256);
        assert!(
            lang.2,
            "256 of 400 values kept, and the field says truncated"
        );
    }

    #[tokio::test]
    async fn vindex_info_is_dirty_after_a_delete_from_the_base_until_it_is_folded() {
        // Consolidate, then VDEL a
        // base row; no delta and no run, one tombstone, and dirty said false
        // while the ladder still had a delete-patch to run.
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        docs_with_rows(&shards, 10, "disk").await;
        let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
        assert!(matches!(folded, Frame::Simple(ref s) if s == "OK"));
        let clean = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(clean["dirty"], Frame::Boolean(false));
        let deleted = skeg_vdel(&args(&["docs", "3"]), &shards, tenant).await;
        assert!(matches!(deleted, Frame::Integer(1)), "{deleted:?}");
        let after_delete = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&after_delete["count"]), 9);
        assert_eq!(
            after_delete["dirty"],
            Frame::Boolean(true),
            "a tombstone is work the ladder owes"
        );
        let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
        assert!(matches!(folded, Frame::Simple(ref s) if s == "OK"));
        let refolded = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(refolded["dirty"], Frame::Boolean(false));
        assert_eq!(int(&refolded["count"]), 9);
    }

    #[tokio::test]
    async fn vindex_info_tells_rows_without_a_payload_from_rows_it_could_not_read() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        for id in 1..=5u64 {
            skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
        }
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&info["rows_considered"]), 5, "every row was looked at");
        assert_eq!(int(&info["payload_rows"]), 0, "none had a payload");
        assert_eq!(
            info["sample_incomplete"],
            Frame::Boolean(false),
            "and nothing failed"
        );
        assert_eq!(info["sample_coverage"], Frame::Double(1.0));
        assert!(info_map(&info["payload_fields"]).is_empty());
        assert_eq!(info["payload_fields_truncated"], Frame::Boolean(false));
    }

    #[test]
    fn vindex_info_legacy_generation_has_no_created_at() {
        assert_eq!(
            crate::shard::generation_millis(crate::shard::IndexGeneration::new(0)),
            0,
            "the legacy generation predates the mint and dates nothing"
        );
        let minted = crate::shard::IndexGeneration::new((1_700_000_000_000_000_000u128) << 64 | 1);
        assert_eq!(crate::shard::generation_millis(minted), 1_700_000_000_000);
    }

    #[tokio::test]
    async fn vindex_info_payload_sample_stops_at_its_byte_budget() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        // Payloads near the 1 MiB ceiling: the byte budget admits one, and
        // payload_rows says how many were read, not how many exist.
        let big = "k=v ".repeat((MAX_PAYLOAD_BYTES - 64) / 4);
        for id in 1..=3u64 {
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::from(big.clone()),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        }
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&info["count"]), 3);
        assert_eq!(
            int(&info["rows_considered"]),
            3,
            "the sample looked at every row"
        );
        assert_eq!(
            int(&info["payload_rows"]),
            1,
            "one blob fits the budget, the second would cross it"
        );
        assert_eq!(
            info["sample_incomplete"],
            Frame::Boolean(true),
            "and INFO says the sample stopped short"
        );
    }

    #[tokio::test]
    async fn vindex_info_dates_the_consolidate_and_clears_dirty_after_it() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        for id in 1..=3u64 {
            skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
        }
        let before = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(
            before["base_written_at"],
            Frame::Null,
            "nothing consolidated yet"
        );
        assert_eq!(before["dirty"], Frame::Boolean(true));

        let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
        assert!(
            matches!(folded, Frame::Simple(ref s) if s == "OK"),
            "{folded:?}"
        );

        let after = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert!(
            matches!(after["base_written_at"], Frame::Integer(ms) if ms > 0),
            "the base was rewritten now: {:?}",
            after["base_written_at"]
        );
        assert_eq!(
            after["dirty"],
            Frame::Boolean(false),
            "delta and runs folded into the base"
        );
        assert_eq!(int(&after["count"]), 3);
    }

    #[tokio::test]
    async fn vindex_info_on_a_missing_index_names_the_index_and_the_way_to_list_them() {
        let (_dir, shards) = fresh_shards().await;
        let reply = skeg_vindex_info(b"nope", &shards, TenantId::ZERO).await;
        let Frame::Error(message) = reply else {
            panic!("a missing index is an error, got {reply:?}");
        };
        assert!(
            message.contains("vindex 'nope' not found") && message.contains("SKEG.VINDEX.LIST"),
            "the error names the index and how to list them: {message}"
        );
    }

    #[tokio::test]
    async fn vindex_info_degrades_to_a_flat_array_on_resp2() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        let info = skeg_vindex_info(b"docs", &shards, tenant).await;
        let Frame::Map(pairs) = &info else {
            panic!("{info:?}");
        };
        let mut out = bytes::BytesMut::new();
        skeg_resp3::encode_frame(&info, skeg_resp3::ProtoVersion::Resp2, &mut out);
        let mut decoder = skeg_resp3::FrameDecoder::new();
        decoder.feed(&out);
        let Some(Frame::Array(items)) = decoder.decode().unwrap() else {
            panic!("RESP2 sees an array of key/value pairs: {out:?}");
        };
        assert_eq!(
            items.len(),
            pairs.len() * 2,
            "one key and one value per field"
        );
        for (i, (k, _)) in pairs.iter().enumerate() {
            assert_eq!(&items[2 * i], k, "keys alternate with values, in order");
        }
        let at = |name: &str| {
            let i = pairs
                .iter()
                .position(|(k, _)| *k == Frame::Simple(name.into()))
                .unwrap();
            &items[2 * i + 1]
        };
        assert_eq!(at("dirty"), &Frame::Integer(0), "a boolean degrades to 0/1");
        assert_eq!(
            at("base_written_at"),
            &Frame::Null,
            "null degrades to the RESP2 null"
        );
        assert!(
            matches!(at("payload_fields"), Frame::Array(_)),
            "the nested map degrades to a nested array: {:?}",
            at("payload_fields")
        );
        let Frame::Bulk(token) = at("incarnation") else {
            panic!(
                "the incarnation is a bulk string on RESP2: {:?}",
                at("incarnation")
            );
        };
        assert_eq!(token.len(), 32, "and keeps its 32 hex digits");
        assert!(
            matches!(at("sample_coverage"), Frame::Bulk(_)),
            "a double degrades to a bulk"
        );
        let mut out3 = bytes::BytesMut::new();
        skeg_resp3::encode_frame(&info, skeg_resp3::ProtoVersion::Resp3, &mut out3);
        assert!(out3.starts_with(b"%"), "RESP3 sees a map: {out3:?}");
    }

    /// The shard directories of `docs` that exist, and whether the registry
    /// names it: what a refused CREATE must have left untouched.
    fn docs_footprint(root: &std::path::Path) -> (usize, bool) {
        let dirs = walkdir(root)
            .into_iter()
            .filter(|p| p.components().any(|c| c.as_os_str() == "vindex-docs"))
            .count();
        let registered = walkdir(root).into_iter().any(|p| {
            p.file_name().is_some_and(|f| f == "vindexes.registry")
                && std::fs::read(&p).is_ok_and(|b| b.windows(4).any(|w| w == b"docs"))
        });
        (dirs, registered)
    }

    #[tokio::test]
    async fn a_refused_create_of_an_existing_name_leaves_the_index_and_its_rows_alone() {
        // A CREATE of an existing name refused by every shard would look
        // "partly created" to the coordinator, whose undo drops the existing
        // index on every shard: the caller hears "already exists" and the
        // data is gone.
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        docs_with_rows(&shards, 5, "disk").await;
        let before = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&before["count"]), 5);
        for form in [vec!["docs", "4", "tq2", "disk"], vec!["docs", "8", "disk"]] {
            let again = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(
                matches!(again, Frame::Error(ref m) if m.contains("already exists")),
                "{form:?}: {again:?}"
            );
            let after = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
            assert_eq!(
                after["count"], before["count"],
                "{form:?}: the rows are still there"
            );
            assert_eq!(
                after["created_at"], before["created_at"],
                "{form:?}: the same incarnation"
            );
        }
    }

    #[tokio::test]
    async fn vindex_create_keyword_form_sets_l_and_info_reads_it_back_across_a_restart() {
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            let created = skeg_vindex_create(
                &args(&["docs", "4", "KIND", "tq2", "BACKEND", "disk", "L", "37"]),
                &shards,
                tenant,
            )
            .await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{created:?}"
            );
            let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
            assert_eq!(int(&info["l"]), 37);
            assert_eq!(text(&info["kind"]), "tq2");
            assert_eq!(text(&info["backend"]), "disk");
            for id in 1..=3u64 {
                skeg_vset(
                    &[
                        Bytes::from_static(b"docs"),
                        Bytes::from(id.to_string()),
                        vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                    ],
                    &shards,
                    tenant,
                    None,
                )
                .await;
            }
            let folded = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
            assert!(matches!(folded, Frame::Simple(ref s) if s == "OK"));
            let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
            assert_eq!(int(&info["l"]), 37, "a consolidate keeps the index's L");
        }
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(
            int(&info["l"]),
            37,
            "a restart reads L back from the header"
        );
        assert!(shards.control_handle().evict(0, "docs").await.unwrap());
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&info["l"]), 37, "and so does the reopen after an evict");
    }

    #[tokio::test]
    async fn vindex_create_positional_forms_are_unchanged_and_default_l_is_the_default() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        for (name, form) in [
            ("a", vec!["a", "4", "disk"]),
            ("b", vec!["b", "4", "tq4", "disk"]),
        ] {
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{form:?}: {created:?}"
            );
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            assert_eq!(
                int(&info["l"]),
                crate::shard::VAMANA_L_SEARCH as i64,
                "{form:?}"
            );
        }
        assert_eq!(
            text(&info_map(&skeg_vindex_info(b"a", &shards, tenant).await)["kind"]),
            "tq2"
        );
        assert_eq!(
            text(&info_map(&skeg_vindex_info(b"b", &shards, tenant).await)["kind"]),
            "tq4"
        );
        // The keyword form without KIND takes the same default as the 3-arg one.
        let created =
            skeg_vindex_create(&args(&["c", "4", "BACKEND", "disk"]), &shards, tenant).await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        assert_eq!(
            text(&info_map(&skeg_vindex_info(b"c", &shards, tenant).await)["kind"]),
            "tq2"
        );
    }

    #[tokio::test]
    async fn vindex_create_starts_from_the_index_defaults_or_the_template_it_names() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let defaults: serde_json::Value = serde_json::from_str(
            r#"{"code":{"type":"tq4"},"search":{"l":77},"graph":{"l_build":20},"rerank":{"mult":3,"floor":1}}"#,
        )
        .unwrap();
        let templates: serde_json::Value = serde_json::from_str(
            r#"{"small":{"code":{"type":"int8"},"search":{"l":33}},
                    "mixed":{"space":{"type":"dot"},"graph":{"space":"cosine"}}}"#,
        )
        .unwrap();
        let d =
            skeg_config::schema::index_settings(Some(&defaults), None, "index_defaults").unwrap();
        let t = skeg_config::schema::templates(Some(&templates), &d).unwrap();
        shards.set_index_settings(
            crate::index_settings::IndexSettings::from_checked(&d, &t).unwrap(),
        );
        let tenant = TenantId::ZERO;
        let ok = |f: &Frame| matches!(f, Frame::Simple(s) if s == "OK");
        let kind_and_l = |info: &std::collections::BTreeMap<String, Frame>| {
            (text(&info["kind"]), int(&info["l"]))
        };
        let contract = |name: &'static str| {
            let shards = &shards;
            async move {
                let scoped = scope_vindex_or_reject(tenant, name).unwrap();
                shards
                    .vindex_info_scoped(&scoped)
                    .await
                    .unwrap()
                    .unwrap()
                    .contract
                    .unwrap()
            }
        };

        let caps = caps_map(&capabilities_of(&shards, None).await);
        assert_eq!(text(&caps["create_default_kind"]), "tq4");
        for form in [vec!["a", "4", "BACKEND", "disk"], vec!["p", "4", "disk"]] {
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(ok(&created), "{form:?}: {created:?}");
            let name = form[0];
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            assert_eq!(kind_and_l(&info), ("tq4".into(), 77), "{form:?}");
            let c = contract(name).await;
            assert_eq!(
                (c.graph.l_build, c.rerank.mult, c.rerank.floor),
                (20, 3, 1),
                "{form:?}"
            );
        }

        let created = skeg_vindex_create(
            &args(&["b", "4", "BACKEND", "disk", "TEMPLATE", "small"]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&created), "{created:?}");
        let info = info_map(&skeg_vindex_info(b"b", &shards, tenant).await);
        assert_eq!(kind_and_l(&info), ("int8".into(), 33));
        assert_eq!(
            contract("b").await.rerank.mult,
            3,
            "the template keeps the defaults it does not name"
        );

        // The keywords win over the template.
        let created = skeg_vindex_create(
            &args(&[
                "c", "4", "TEMPLATE", "small", "KIND", "tq2", "L", "50", "BACKEND", "disk",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&created), "{created:?}");
        let info = info_map(&skeg_vindex_info(b"c", &shards, tenant).await);
        assert_eq!(kind_and_l(&info), ("tq2".into(), 50));

        // The template's graph space goes with the template's metric: a
        // request that names the metric builds the graph in it.
        for (name, more, graph_space) in [
            ("m", &[][..], "cosine"),
            ("d", &["METRIC", "dot"][..], "dot"),
            (
                "g",
                &["METRIC", "dot", "GRAPHSPACE", "cosine"][..],
                "cosine",
            ),
        ] {
            let mut form = vec![name, "8", "BACKEND", "disk", "TEMPLATE", "mixed"];
            form.extend(more);
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(ok(&created), "{form:?}: {created:?}");
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            assert_eq!(
                (text(&info["metric"]), text(&info["graph_space"])),
                ("dot".into(), graph_space.into()),
                "{form:?}"
            );
        }

        // An index asked for again under the same table is the same index;
        // under another, it differs.
        let again = skeg_vindex_create(
            &args(&[
                "b",
                "4",
                "BACKEND",
                "disk",
                "TEMPLATE",
                "small",
                "IFNOTEXISTS",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&again), "{again:?}");
        let other = skeg_vindex_create(
            &args(&[
                "b",
                "4",
                "BACKEND",
                "disk",
                "KIND",
                "int8",
                "L",
                "33",
                "IFNOTEXISTS",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&other), "the same table reached by keywords: {other:?}");

        let refused = skeg_vindex_create(
            &args(&["n", "4", "BACKEND", "disk", "TEMPLATE", "large"]),
            &shards,
            tenant,
        )
        .await;
        let Frame::Error(message) = refused else {
            panic!("an unknown template must be refused, got {refused:?}");
        };
        assert!(
            message.contains("large") && message.contains("small"),
            "{message}"
        );
        assert!(matches!(
            skeg_vindex_info(b"n", &shards, tenant).await,
            Frame::Error(_) | Frame::Null
        ));
    }

    #[test]
    fn if_not_exists_refuses_an_index_whose_rerank_differs() {
        let mut theirs = IndexContract::legacy_cosine(QuantKind::TurboQuant { bits: 2 }, 100);
        theirs.rerank.mult += 1;
        let mine = IndexContract::legacy_cosine(QuantKind::TurboQuant { bits: 2 }, 100);
        let Some(field) = differing_tuning(&mine, &theirs) else {
            panic!("a rerank that differs must be named");
        };
        assert!(field.contains("rerank"), "{field}");
        assert_eq!(differing_tuning(&mine, &mine), None);

        let spec = VindexCreateSpec {
            raw_name: "docs".into(),
            dim: 8,
            kind: mine.code.to_wire().unwrap(),
            backend: 1,
            persistence: crate::shard::Persistence::Durable,
            l_search: Some(mine.search.l),
            space: mine.space,
            graph: Some((mine.graph.kind, mine.graph.space)),
            base: IndexSettings::builtin().base(None).unwrap(),
            if_not_exists: true,
        };
        let row = |contract: IndexContract| crate::shard::VindexInfoRow {
            persistence: crate::shard::Persistence::Durable,
            dim: 8,
            kind: contract.code.to_wire().unwrap(),
            backend: 1,
            r: contract.graph.degree,
            l: contract.search.l,
            generation: 1,
            contract: Some(contract),
            count: 0,
            delta: 0,
            runs: 0,
            tombs: 0,
            base: 0,
            dirty: false,
            bytes_disk: None,
            bytes_ram: 0,
            ram: crate::shard::RamParts::default(),
            bytes_mapped: 0,
            graph_heap: 0,
            graph_mapped: 0,
            codes_heap: 0,
            codes_mapped: 0,
            query_cache_heap: 0,
            query_cache_budget: 0,
            created_ms: 0,
            base_written_ms: 0,
            rows_considered: 0,
            payload_rows: 0,
            sample_incomplete: false,
            fields: Vec::new(),
            fields_truncated: false,
        };
        assert!(matches!(
            same_or_divergent(&spec, &row(mine)),
            Frame::Simple(_)
        ));
        let Frame::Error(message) = same_or_divergent(&spec, &row(theirs)) else {
            panic!("an index whose rerank differs is not the one asked for");
        };
        assert!(message.contains("rerank mult"), "{message}");
    }

    #[tokio::test]
    async fn vindex_create_takes_metric_graph_and_graph_space_and_info_reports_them() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let tenant = TenantId::ZERO;
        let ok = |f: &Frame| matches!(f, Frame::Simple(s) if s == "OK");
        let created = skeg_vindex_create(
            &args(&[
                "d",
                "4",
                "metric",
                "Cosine",
                "BACKEND",
                "disk",
                "graph",
                "VAMANA",
                "GraphSpace",
                "cosine",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&created), "{created:?}");
        let info = info_map(&skeg_vindex_info(b"d", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "cosine");
        assert_eq!(text(&info["graph"]), "vamana");
        assert_eq!(text(&info["graph_space"]), "cosine");

        // Without the keywords the index is what it always was, and asking
        // for it again with them names the same index.
        let plain =
            skeg_vindex_create(&args(&["p", "4", "BACKEND", "disk"]), &shards, tenant).await;
        assert!(ok(&plain), "{plain:?}");
        let info = info_map(&skeg_vindex_info(b"p", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "cosine");
        assert_eq!(text(&info["graph_space"]), "cosine");
        let again = skeg_vindex_create(
            &args(&[
                "p",
                "4",
                "BACKEND",
                "disk",
                "METRIC",
                "cosine",
                "IFNOTEXISTS",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&again), "{again:?}");

        // METRIC dot builds its graph in dot.
        let dot = skeg_vindex_create(
            &args(&["dotted", "8", "BACKEND", "disk", "METRIC", "dot"]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&dot), "{dot:?}");
        let info = info_map(&skeg_vindex_info(b"dotted", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "dot");
        assert_eq!(text(&info["graph_space"]), "dot");

        // GRAPHSPACE cosine keeps the graph and the codes cosine, so every
        // code is served.
        let mixed = skeg_vindex_create(
            &args(&[
                "mixed",
                "8",
                "KIND",
                "int8",
                "BACKEND",
                "disk",
                "METRIC",
                "dot",
                "GRAPHSPACE",
                "cosine",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&mixed), "{mixed:?}");
        let info = info_map(&skeg_vindex_info(b"mixed", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "dot");
        assert_eq!(text(&info["graph_space"]), "cosine");

        // METRIC l2 is served over a cosine graph.
        let l2 = skeg_vindex_create(
            &args(&[
                "euclid",
                "8",
                "BACKEND",
                "disk",
                "METRIC",
                "l2",
                "GRAPHSPACE",
                "cosine",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&l2), "{l2:?}");
        let info = info_map(&skeg_vindex_info(b"euclid", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "l2");
        assert_eq!(text(&info["graph_space"]), "cosine");

        // A flat index has a metric and no graph.
        let flat = skeg_vindex_create(
            &args(&[
                "f",
                "4",
                "BACKEND",
                "flat",
                "PERSISTENCE",
                "ephemeral",
                "METRIC",
                "cosine",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(ok(&flat), "{flat:?}");
        let info = info_map(&skeg_vindex_info(b"f", &shards, tenant).await);
        assert_eq!(text(&info["metric"]), "cosine");
        assert_eq!(info["graph"], Frame::Null);
        assert_eq!(info["graph_space"], Frame::Null);
    }

    /// `METRIC l2` alone builds its graph in L2, and a filtered search over
    /// it, on one shard or two, returns the matching rows nearest by distance.
    #[tokio::test]
    async fn a_filtered_search_of_an_l2_index_returns_the_nearest_matches() {
        let tenant = TenantId::ZERO;
        let row = |id: u32| -> Vec<f32> {
            let scale = 0.5 + (id % 7) as f32 / 4.0;
            (0..8u32)
                .map(|d| (((id * 31 + d * 17) % 23) as f32 - 11.0) / 11.0 * scale)
                .collect()
        };
        let query = row(3);
        let mut want: Vec<(f32, u32)> = (0..200)
            .filter(|id| id % 2 == 1)
            .map(|id| (skeg_vector::Space::L2.similarity(&query, &row(id)), id))
            .collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let want: Vec<Bytes> = want[..5]
            .iter()
            .map(|(_, id)| Bytes::from(id.to_string()))
            .collect();

        for count in [1, 2] {
            let dir = TempDir::new().unwrap();
            let shards = ShardSet::open(dir.path(), count).unwrap();
            let made = skeg_vindex_create(
                &args(&["d", "8", "BACKEND", "disk", "METRIC", "l2"]),
                &shards,
                tenant,
            )
            .await;
            assert!(matches!(made, Frame::Simple(_)), "{made:?}");
            let info = info_map(&skeg_vindex_info(b"d", &shards, tenant).await);
            assert_eq!(text(&info["metric"]), "l2");
            assert_eq!(text(&info["graph_space"]), "l2");
            for id in 0..200u32 {
                let who: &[u8] = if id % 2 == 1 {
                    b"user=alice"
                } else {
                    b"user=bob"
                };
                let set = skeg_vset(
                    &[
                        Bytes::from_static(b"d"),
                        Bytes::from(id.to_string()),
                        vec_arg(&row(id)),
                        Bytes::from_static(b"PAYLOAD"),
                        Bytes::copy_from_slice(who),
                    ],
                    &shards,
                    tenant,
                    None,
                )
                .await;
                assert!(matches!(set, Frame::Simple(_)), "{set:?}");
            }
            let search = [
                Bytes::from_static(b"d"),
                Bytes::from_static(b"5"),
                Bytes::from_static(b"0"),
                vec_arg(&query),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"user = alice"),
            ];
            for when in ["in the delta", "folded"] {
                let Frame::Array(items) = skeg_vsearch(&search, &shards, tenant).await else {
                    panic!("{when}: not a list of hits");
                };
                let ids: Vec<Bytes> = items
                    .iter()
                    .step_by(2)
                    .map(|f| match f {
                        Frame::Bulk(b) => b.clone(),
                        other => panic!("expected an id, got {other:?}"),
                    })
                    .collect();
                assert_eq!(ids, want, "{count} shards, {when}");
                shards.vindex_consolidate("d").await.unwrap();
            }
            shards.shutdown().await.unwrap();
        }
    }

    /// Rows of very different lengths, and one long row at a wide angle to the
    /// query that wins in dot and L2 without winning in cosine.
    fn metric_rows() -> Vec<(u64, Vec<f32>)> {
        let pad = |x: f32, y: f32, z: f32| vec![x, y, z, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut rows: Vec<(u64, Vec<f32>)> = (0..20u64)
            .flat_map(|i| {
                let t = i as f32 / 100.0;
                [(i, pad(1.0, t, 0.0)), (100 + i, pad(t, 1.0, 0.1))]
            })
            .collect();
        rows.push((999, pad(6.0, 7.0, 0.0)));
        rows
    }

    fn metric_query() -> Vec<f32> {
        vec![10.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Writes `metric_rows` into `name`, every other row tagged `alice`.
    async fn write_metric_rows(shards: &ShardSet, name: &str) {
        for (id, row) in metric_rows() {
            let who: &[u8] = if id % 2 == 1 {
                b"user=alice"
            } else {
                b"user=bob"
            };
            let set = skeg_vset(
                &[
                    Bytes::from(name.to_owned()),
                    Bytes::from(id.to_string()),
                    vec_arg(&row),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::copy_from_slice(who),
                ],
                shards,
                TenantId::ZERO,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(_)), "{set:?}");
        }
    }

    /// The whole reply to a search of `name` for the metric query.
    async fn metric_search(shards: &ShardSet, name: &str, filtered: bool) -> Frame {
        let mut search = vec![
            Bytes::from(name.to_owned()),
            Bytes::from_static(b"5"),
            Bytes::from_static(b"0"),
            vec_arg(&metric_query()),
        ];
        if filtered {
            search.push(Bytes::from_static(b"FILTER"));
            search.push(Bytes::from_static(b"user = alice"));
        }
        skeg_vsearch(&search, shards, TenantId::ZERO).await
    }

    /// The ids of the five best rows by brute force.
    fn metric_best(space: Space, filtered: bool) -> Vec<String> {
        let query = metric_query();
        let mut all: Vec<(f32, u64)> = metric_rows()
            .iter()
            .filter(|(id, _)| !filtered || id % 2 == 1)
            .map(|(id, row)| (space.similarity(&query, row), *id))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        all[..5].iter().map(|(_, id)| id.to_string()).collect()
    }

    fn hit_ids(reply: &Frame) -> Vec<String> {
        let Frame::Array(items) = reply else {
            panic!("not a list of hits: {reply:?}");
        };
        items.iter().step_by(2).map(text).collect()
    }

    fn flat_form<'a>(name: &'a str, kind: &'a str, metric: &'a str) -> Vec<&'a str> {
        vec![
            name,
            "8",
            "KIND",
            kind,
            "BACKEND",
            "flat",
            "PERSISTENCE",
            "ephemeral",
            "METRIC",
            metric,
        ]
    }

    #[tokio::test]
    async fn a_flat_dot_or_l2_index_answers_as_a_disk_index_on_several_shards() {
        let tenant = TenantId::ZERO;
        for (space, kind) in [
            (Space::Dot, "f32"),
            (Space::Dot, "tq2"),
            (Space::Dot, "tq4"),
            (Space::L2, "f32"),
            (Space::L2, "tq2"),
            (Space::L2, "tq4"),
        ] {
            let what = format!("{} {kind}", space.name());
            let dir = TempDir::new().unwrap();
            let shards = ShardSet::open(dir.path(), 3).unwrap();
            let made =
                skeg_vindex_create(&args(&flat_form("f", kind, space.name())), &shards, tenant)
                    .await;
            assert!(matches!(made, Frame::Simple(_)), "{what}: {made:?}");
            let made = skeg_vindex_create(
                &args(&["d", "8", "BACKEND", "disk", "METRIC", space.name()]),
                &shards,
                tenant,
            )
            .await;
            assert!(matches!(made, Frame::Simple(_)), "{made:?}");
            write_metric_rows(&shards, "f").await;
            write_metric_rows(&shards, "d").await;

            let info = info_map(&skeg_vindex_info(b"f", &shards, tenant).await);
            assert_eq!(text(&info["metric"]), space.name(), "{what}");
            assert_eq!(info["graph"], Frame::Null, "{what}");
            assert_eq!(info["graph_space"], Frame::Null, "{what}");

            let check = async |when: &str| {
                for filtered in [false, true] {
                    let got = metric_search(&shards, "f", filtered).await;
                    assert_eq!(
                        hit_ids(&got),
                        metric_best(space, filtered),
                        "{what}, {when}, filtered {filtered}"
                    );
                    let disk = metric_search(&shards, "d", filtered).await;
                    assert_eq!(got, disk, "{what}, {when}, filtered {filtered}");
                }
            };
            check("written").await;

            let again = async |metric: &str| {
                let mut form = flat_form("f", kind, metric);
                form.push("IFNOTEXISTS");
                skeg_vindex_create(&args(&form), &shards, tenant).await
            };
            let same = again(space.name()).await;
            assert!(matches!(same, Frame::Simple(_)), "{what}: {same:?}");
            let other = if space == Space::Dot { "l2" } else { "dot" };
            for metric in ["cosine", other] {
                let Frame::Error(e) = again(metric).await else {
                    panic!("{what}: {metric} was taken for the same index");
                };
                assert!(e.contains("different metric"), "{what}: {e}");
            }

            for change in [&["f", "METRIC", "cosine"][..], &["f", "L", "9"]] {
                let Frame::Error(e) = skeg_vindex_alter(&args(change), &shards, tenant).await
                else {
                    panic!("{what}: ALTER {change:?} of a flat index was taken");
                };
                assert!(e.contains("disk index"), "{what}: {e}");
            }

            // A routed index asks every shard: the router ranks them by angle.
            let scoped = scope_vindex_or_reject(tenant, "f").unwrap();
            shards.reshard(&scoped, 0.25, 15, 0).await.unwrap();
            let probed: Vec<String> = shards
                .vsearch_with_probe(&scoped, metric_query(), 5, 0, 0, false, None, 1)
                .await
                .unwrap()
                .hits
                .iter()
                .map(|h| h.0.to_string())
                .collect();
            assert_eq!(probed, metric_best(space, false), "{what}: probed");
            for filtered in [false, true] {
                let got = metric_search(&shards, "f", filtered).await;
                assert_eq!(
                    hit_ids(&got),
                    metric_best(space, filtered),
                    "{what}: resharded"
                );
            }
            shards.overlap(&scoped, 1.0, 0).await.unwrap();
            for filtered in [false, true] {
                let got = metric_search(&shards, "f", filtered).await;
                assert_eq!(
                    hit_ids(&got),
                    metric_best(space, filtered),
                    "{what}: overlapped"
                );
            }
            let info = info_map(&skeg_vindex_info(b"f", &shards, tenant).await);
            assert_eq!(text(&info["metric"]), space.name(), "{what}: resharded");
            shards.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_flat_dot_or_l2_index_refuses_codes_that_drop_the_length() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let tenant = TenantId::ZERO;
        for metric in ["dot", "l2"] {
            for kind in ["int8", "tq1", "binary"] {
                let form = flat_form("f", kind, metric);
                let Frame::Error(e) = skeg_vindex_create(&args(&form), &shards, tenant).await
                else {
                    panic!("{metric} {kind} was taken");
                };
                assert!(e.contains("served: f32, tq2, tq4"), "{metric} {kind}: {e}");
                assert!(shards.vindex_info_scoped("f").await.unwrap().is_none());
                // The in-process door refuses it too.
                let space = Space::from_name(metric).unwrap();
                let code = QuantKind::from_wire(parse_kind_arg(&args(&[kind])[0]).unwrap());
                let refused = shards
                    .vindex_create_scoped_flat(
                        "f",
                        8,
                        code.unwrap().to_wire().unwrap(),
                        Persistence::Ephemeral,
                        space,
                    )
                    .await;
                assert!(refused.is_err(), "{metric} {kind}: {refused:?}");
                assert!(shards.vindex_info_scoped("f").await.unwrap().is_none());
            }
        }
        // A durable one would come back from a restart as a disk index.
        let kind = QuantKind::F32.to_wire().unwrap();
        let refused = shards
            .vindex_create_scoped_flat("f", 8, kind, Persistence::Durable, Space::Dot)
            .await;
        assert!(refused.is_err(), "{refused:?}");
        assert!(shards.vindex_info_scoped("f").await.unwrap().is_none());
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn a_flat_index_takes_its_metric_from_the_index_defaults_or_a_template() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let defaults: serde_json::Value =
            serde_json::from_str(r#"{"space":{"type":"dot"}}"#).unwrap();
        let templates: serde_json::Value =
            serde_json::from_str(r#"{"near":{"space":{"type":"l2"}}}"#).unwrap();
        let d =
            skeg_config::schema::index_settings(Some(&defaults), None, "index_defaults").unwrap();
        let t = skeg_config::schema::templates(Some(&templates), &d).unwrap();
        shards.set_index_settings(
            crate::index_settings::IndexSettings::from_checked(&d, &t).unwrap(),
        );
        let tenant = TenantId::ZERO;
        for (name, extra, want) in [
            ("a", &[][..], "dot"),
            ("b", &["TEMPLATE", "near"][..], "l2"),
            ("c", &["METRIC", "cosine"][..], "cosine"),
        ] {
            let mut form = vec![name, "8", "BACKEND", "flat", "PERSISTENCE", "ephemeral"];
            form.extend_from_slice(extra);
            let made = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(matches!(made, Frame::Simple(_)), "{name}: {made:?}");
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            assert_eq!(text(&info["metric"]), want, "{name}");
            assert_eq!(info["graph"], Frame::Null, "{name}");
            form.push("IFNOTEXISTS");
            let again = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(matches!(again, Frame::Simple(_)), "{name}: {again:?}");
        }
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn vindex_alter_changes_what_it_names_and_info_reports_it() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let tenant = TenantId::from_bytes([7; 16]);
        let made = skeg_vindex_create(&args(&["d", "8", "BACKEND", "disk"]), &shards, tenant).await;
        assert!(matches!(made, Frame::Simple(_)), "{made:?}");
        let served = async |change: &[&str]| {
            let answer = skeg_vindex_alter(&args(change), &shards, tenant).await;
            let info = info_map(&skeg_vindex_info(b"d", &shards, tenant).await);
            let config = (
                text(&info["metric"]).to_owned(),
                text(&info["graph_space"]).to_owned(),
                info["l"].clone(),
            );
            (answer, config)
        };
        let config =
            |metric: &str, graph: &str, l| (metric.to_owned(), graph.to_owned(), Frame::Integer(l));
        for (change, want) in [
            (
                &["d", "graphspace", "cosine", "Metric", "DOT"][..],
                config("dot", "cosine", 100),
            ),
            (&["d", "L", "77"], config("dot", "cosine", 77)),
            (
                &["d", "METRIC", "cosine", "L", "50"],
                config("cosine", "cosine", 50),
            ),
            (&["d", "METRIC", "dot"], config("dot", "dot", 50)),
            (&["d", "KIND", "tq4"], config("dot", "dot", 50)),
            (&["d", "METRIC", "cosine"], config("cosine", "cosine", 50)),
            (
                &["d", "METRIC", "l2", "GRAPHSPACE", "cosine"],
                config("l2", "cosine", 50),
            ),
            (&["d", "METRIC", "l2"], config("l2", "l2", 50)),
            (&["d", "METRIC", "dot"], config("dot", "dot", 50)),
            (&["d", "METRIC", "l2"], config("l2", "l2", 50)),
            (&["d", "METRIC", "cosine"], config("cosine", "cosine", 50)),
        ] {
            let (answer, now) = served(change).await;
            assert!(
                matches!(&answer, Frame::Simple(s) if s == "OK"),
                "{answer:?}"
            );
            assert_eq!(now, want, "{change:?}");
        }

        for (change, says) in [
            (
                &["d", "METRIC", "dot", "KIND", "tq1"][..],
                "under a dot graph",
            ),
            (&["d", "METRIC", "l1"], "METRIC 'l1'"),
            (
                &["d", "METRIC", "l2", "GRAPHSPACE", "dot"],
                "use GRAPHSPACE cosine",
            ),
            (&["d", "METRIC", "l2", "KIND", "int8"], "under an l2 graph"),
            (&["d", "GRAPH", "hnsw"], "GRAPH 'hnsw'"),
            (&["d", "L", "0"], "at least 1"),
            (&["d", "L", "1", "l", "2"], "L given twice"),
            (&["d", "L", "1", "METRIC"], "METRIC needs a value"),
            (&["d", "BACKEND", "flat"], "unknown keyword 'BACKEND'"),
        ] {
            let (answer, now) = served(change).await;
            let Frame::Error(e) = &answer else {
                panic!("{change:?} was not refused: {answer:?}");
            };
            assert!(e.contains(says), "{change:?}: {e}");
            assert_eq!(now, config("cosine", "cosine", 50), "{change:?}");
        }
        // Another tenant's index of the same name is not this one.
        let other = skeg_vindex_alter(&args(&["d", "L", "9"]), &shards, TenantId::ZERO).await;
        assert!(matches!(other, Frame::Error(_)), "{other:?}");
        shards.shutdown().await.unwrap();
    }

    /// An index altered to a template is what a create from it makes, whatever
    /// it was before, and the other keywords win over it as they do there.
    #[tokio::test]
    async fn vindex_alter_to_a_template_gives_what_a_create_from_it_gives() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let templates: serde_json::Value = serde_json::from_str(
            r#"{"near":{"space":{"type":"l2"},"code":{"type":"tq4"},"search":{"l":60},
                        "graph":{"l_build":70},"rerank":{"mult":5,"floor":90,"stop":true},"cache":{"size":3}},
                "mixed":{"space":{"type":"dot"},"graph":{"space":"cosine"}}}"#,
        )
        .unwrap();
        let d = skeg_config::schema::index_settings(None, None, "index_defaults").unwrap();
        let t = skeg_config::schema::templates(Some(&templates), &d).unwrap();
        shards.set_index_settings(
            crate::index_settings::IndexSettings::from_checked(&d, &t).unwrap(),
        );
        let tenant = TenantId::ZERO;
        let contract = async |name: &str| {
            let row = shards.vindex_info_scoped(name).await.unwrap().unwrap();
            row.contract.unwrap()
        };
        let made = skeg_vindex_create(
            &args(&["d", "8", "KIND", "int8", "BACKEND", "disk", "L", "33"]),
            &shards,
            tenant,
        )
        .await;
        assert!(matches!(made, Frame::Simple(_)), "{made:?}");
        let rerank = async |name: &str| {
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            let Frame::Map(rows) = &info["rerank"] else {
                return None;
            };
            let of = |want: &str| {
                rows.iter()
                    .find(|(k, _)| text(k) == want)
                    .unwrap()
                    .1
                    .clone()
            };
            let Frame::Boolean(stop) = of("stop") else {
                panic!("stop is not a boolean");
            };
            Some((int(&of("mult")), int(&of("floor")), stop))
        };
        let made_with = contract("d").await.rerank;
        assert_eq!(
            rerank("d").await,
            Some((i64::from(made_with.mult), i64::from(made_with.floor), false))
        );
        let flat = &["f", "8", "BACKEND", "flat", "PERSISTENCE", "ephemeral"];
        let made = skeg_vindex_create(&args(flat), &shards, tenant).await;
        assert!(matches!(made, Frame::Simple(_)), "{made:?}");
        assert_eq!(rerank("f").await, None);
        for (i, words) in [
            &["TEMPLATE", "near"][..],
            &["TEMPLATE", "mixed"],
            &["METRIC", "dot", "TEMPLATE", "mixed"],
            &["L", "44", "TEMPLATE", "near", "KIND", "tq2"],
            &["TEMPLATE", "near", "METRIC", "cosine"],
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("c{i}");
            let mut create = vec![name.as_str(), "8", "BACKEND", "disk"];
            create.extend_from_slice(words);
            let made = skeg_vindex_create(&args(&create), &shards, tenant).await;
            assert!(matches!(made, Frame::Simple(_)), "{words:?}: {made:?}");
            let mut alter = vec!["d"];
            alter.extend_from_slice(words);
            let done = skeg_vindex_alter(&args(&alter), &shards, tenant).await;
            assert!(matches!(done, Frame::Simple(_)), "{words:?}: {done:?}");
            let now = contract("d").await;
            assert_eq!(now, contract(&name).await, "{words:?}");
            if words == ["TEMPLATE", "near"] {
                assert_eq!((now.space, now.graph.space), (Space::L2, Space::L2));
                assert_eq!((now.search.l, now.graph.l_build), (60, 70));
                assert_eq!((now.rerank.mult, now.rerank.floor), (5, 90));
                assert!(now.rerank.stop);
                assert_eq!(now.cache_mib, Some(3));
                assert_eq!(rerank("d").await, Some((5, 90, true)));
            } else if words == ["TEMPLATE", "mixed"] {
                assert_eq!((now.space, now.graph.space), (Space::Dot, Space::Cosine));
            }
        }
        let before = contract("d").await;
        for (words, says) in [
            (&["d", "TEMPLATE", "far"][..], "unknown TEMPLATE 'far'"),
            (
                &["d", "TEMPLATE", "near", "template", "near"],
                "TEMPLATE given twice",
            ),
        ] {
            let Frame::Error(e) = skeg_vindex_alter(&args(words), &shards, tenant).await else {
                panic!("{words:?} was not refused");
            };
            assert!(e.contains(says), "{words:?}: {e}");
            assert_eq!(contract("d").await, before, "{words:?}");
        }
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn vindex_alter_to_a_template_whose_code_does_not_fit_the_dim_changes_nothing() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let templates: serde_json::Value =
            serde_json::from_str(r#"{"packed":{"code":{"type":"tq2"},"search":{"l":60}}}"#)
                .unwrap();
        let d = skeg_config::schema::index_settings(None, None, "index_defaults").unwrap();
        let t = skeg_config::schema::templates(Some(&templates), &d).unwrap();
        shards.set_index_settings(
            crate::index_settings::IndexSettings::from_checked(&d, &t).unwrap(),
        );
        let tenant = TenantId::ZERO;
        let made = skeg_vindex_create(
            &args(&["d", "7", "KIND", "int8", "BACKEND", "disk", "L", "33"]),
            &shards,
            tenant,
        )
        .await;
        assert!(matches!(made, Frame::Simple(_)), "{made:?}");
        for id in 0..20u64 {
            let row: Vec<f32> = (0..7)
                .map(|d| ((id * 5 + d * 3) % 11) as f32 + 1.0)
                .collect();
            shards.vset("d", id, row, 0, None, None).await.unwrap();
        }
        let query = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let answer = async || {
            let hits = shards
                .vsearch("d", query.clone(), 5, 0, 0, false, None)
                .await;
            hits.unwrap().hits
        };
        let contract = async || {
            let row = shards.vindex_info_scoped("d").await.unwrap().unwrap();
            row.contract
        };
        let (hits, before) = (answer().await, contract().await);
        assert_eq!(hits.len(), 5);
        let done = skeg_vindex_alter(&args(&["d", "TEMPLATE", "packed"]), &shards, tenant).await;
        assert!(matches!(done, Frame::Error(_)), "{done:?}");
        assert_eq!(contract().await, before);
        assert_eq!(answer().await, hits);
        // The index is not left held: a change that fits still goes through.
        let fits = args(&["d", "TEMPLATE", "packed", "KIND", "int8"]);
        let done = skeg_vindex_alter(&fits, &shards, tenant).await;
        assert!(matches!(done, Frame::Simple(_)), "{done:?}");
        assert_eq!(contract().await.unwrap().search.l, 60);
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn vindex_create_refuses_a_bad_keyword_form_before_touching_disk_or_registry() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let tenant = TenantId::ZERO;
        let refused: Vec<(&str, Vec<&str>, &str)> = vec![
            (
                "BACKEND flat, refused outright before L is even considered",
                vec!["docs", "4", "BACKEND", "flat", "L", "37"],
                "flat",
            ),
            (
                "L that is not a number",
                vec!["docs", "4", "BACKEND", "disk", "L", "many"],
                "L",
            ),
            (
                "L zero",
                vec!["docs", "4", "BACKEND", "disk", "L", "0"],
                "L",
            ),
            (
                "L twice",
                vec!["docs", "4", "BACKEND", "disk", "L", "37", "L", "38"],
                "twice",
            ),
            (
                "L past the engine's ceiling",
                vec!["docs", "4", "BACKEND", "disk", "L", "4294967295"],
                "at most",
            ),
            (
                "IFNOTEXISTS twice",
                vec!["docs", "4", "BACKEND", "disk", "IFNOTEXISTS", "IFNOTEXISTS"],
                "twice",
            ),
            (
                "unknown keyword",
                vec!["docs", "4", "BACKEND", "disk", "R", "64"],
                "R",
            ),
            (
                "keyword without value",
                vec!["docs", "4", "BACKEND", "disk", "L"],
                "L",
            ),
            ("no BACKEND", vec!["docs", "4", "KIND", "tq2"], "BACKEND"),
            (
                "KIND twice",
                vec!["docs", "4", "KIND", "tq2", "KIND", "tq4", "BACKEND", "disk"],
                "twice",
            ),
            (
                "METRIC dot with a code dot is not served on",
                vec![
                    "docs", "8", "KIND", "int8", "BACKEND", "disk", "METRIC", "dot",
                ],
                "under a dot graph",
            ),
            (
                "METRIC l2 with a code an l2 graph is not served on",
                vec![
                    "docs", "8", "KIND", "tq1", "BACKEND", "disk", "METRIC", "l2",
                ],
                "under an l2 graph",
            ),
            (
                "a metric this build does not serve",
                vec!["docs", "4", "BACKEND", "disk", "METRIC", "manhattan"],
                "manhattan",
            ),
            (
                "METRIC twice",
                vec![
                    "docs", "4", "BACKEND", "disk", "METRIC", "cosine", "METRIC", "cosine",
                ],
                "twice",
            ),
            (
                "a graph this build does not serve",
                vec!["docs", "4", "BACKEND", "disk", "GRAPH", "hnsw"],
                "hnsw",
            ),
            (
                "a graph space this build does not serve",
                vec!["docs", "4", "BACKEND", "disk", "GRAPHSPACE", "manhattan"],
                "manhattan",
            ),
            (
                "GRAPHSPACE without value",
                vec!["docs", "4", "BACKEND", "disk", "GRAPHSPACE"],
                "GRAPHSPACE",
            ),
            (
                "GRAPH on a flat index",
                vec![
                    "docs",
                    "4",
                    "BACKEND",
                    "flat",
                    "PERSISTENCE",
                    "ephemeral",
                    "GRAPH",
                    "vamana",
                ],
                "GRAPH",
            ),
            (
                "GRAPHSPACE on a flat index",
                vec![
                    "docs",
                    "4",
                    "BACKEND",
                    "flat",
                    "PERSISTENCE",
                    "ephemeral",
                    "GRAPHSPACE",
                    "cosine",
                ],
                "GRAPHSPACE",
            ),
        ];
        for (case, form, names) in refused {
            let reply = skeg_vindex_create(&args(&form), &shards, tenant).await;
            let Frame::Error(message) = reply else {
                panic!("{case}: must be refused, got {reply:?}");
            };
            assert!(
                message.contains(names),
                "{case}: the refusal names the problem: {message}"
            );
            assert_eq!(
                docs_footprint(dir.path()),
                (0, false),
                "{case}: nothing was created"
            );
        }
    }

    #[tokio::test]
    async fn vindex_create_ifnotexists_is_a_no_op_on_an_identical_index_and_an_error_on_a_divergent_one()
     {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let form = [
            "docs",
            "4",
            "KIND",
            "tq2",
            "BACKEND",
            "disk",
            "L",
            "37",
            "IFNOTEXISTS",
        ];
        let first = skeg_vindex_create(&args(&form), &shards, tenant).await;
        assert!(
            matches!(first, Frame::Simple(ref s) if s == "OK"),
            "{first:?}"
        );
        let created = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        let again = skeg_vindex_create(&args(&form), &shards, tenant).await;
        assert!(
            matches!(again, Frame::Simple(ref s) if s == "OK"),
            "identical: a no-op, {again:?}"
        );
        let after = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(
            created["created_at"], after["created_at"],
            "the same incarnation"
        );
        // Without IFNOTEXISTS an existing name is still an error.
        let plain = skeg_vindex_create(&args(&form[..8]), &shards, tenant).await;
        assert!(matches!(plain, Frame::Error(_)), "{plain:?}");
        // Divergent in one field: an error that names the field.
        for (field, divergent) in [
            (
                "dim",
                [
                    "docs",
                    "8",
                    "KIND",
                    "tq2",
                    "BACKEND",
                    "disk",
                    "L",
                    "37",
                    "IFNOTEXISTS",
                ],
            ),
            (
                "kind",
                [
                    "docs",
                    "4",
                    "KIND",
                    "tq4",
                    "BACKEND",
                    "disk",
                    "L",
                    "37",
                    "IFNOTEXISTS",
                ],
            ),
            (
                "l",
                [
                    "docs",
                    "4",
                    "KIND",
                    "tq2",
                    "BACKEND",
                    "disk",
                    "L",
                    "38",
                    "IFNOTEXISTS",
                ],
            ),
        ] {
            let reply = skeg_vindex_create(&args(&divergent), &shards, tenant).await;
            let Frame::Error(message) = reply else {
                panic!("{field}: divergent must be an error, got {reply:?}");
            };
            assert!(
                message.contains(field),
                "{field}: the error names the field: {message}"
            );
        }
        // IFNOTEXISTS does not let a refused backend through either, even
        // naming an index that already exists: the refusal happens during
        // parsing, before IFNOTEXISTS's own divergence check ever runs.
        let flat_despite_ifnotexists =
            ["docs", "4", "KIND", "tq2", "BACKEND", "flat", "IFNOTEXISTS"];
        let reply = skeg_vindex_create(&args(&flat_despite_ifnotexists), &shards, tenant).await;
        assert!(
            matches!(reply, Frame::Error(ref m) if m.contains("flat")),
            "{reply:?}"
        );
    }

    #[tokio::test]
    async fn two_identical_ifnotexists_creates_racing_both_succeed_with_one_incarnation() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let form = args(&[
            "docs",
            "4",
            "KIND",
            "tq2",
            "BACKEND",
            "disk",
            "L",
            "37",
            "IFNOTEXISTS",
        ]);
        let (a, b) = tokio::join!(
            skeg_vindex_create(&form, &shards, tenant),
            skeg_vindex_create(&form, &shards, tenant),
        );
        assert!(matches!(a, Frame::Simple(ref s) if s == "OK"), "{a:?}");
        assert!(matches!(b, Frame::Simple(ref s) if s == "OK"), "{b:?}");
        let info = info_map(&skeg_vindex_info(b"docs", &shards, tenant).await);
        assert_eq!(int(&info["l"]), 37);
        assert_eq!(int(&info["count"]), 0);
    }

    #[tokio::test]
    async fn two_divergent_ifnotexists_creates_racing_have_one_winner_and_an_error_naming_it() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let with_37 = args(&[
            "docs",
            "4",
            "KIND",
            "tq2",
            "BACKEND",
            "disk",
            "L",
            "37",
            "IFNOTEXISTS",
        ]);
        let with_38 = args(&[
            "docs",
            "4",
            "KIND",
            "tq2",
            "BACKEND",
            "disk",
            "L",
            "38",
            "IFNOTEXISTS",
        ]);
        let (a, b) = tokio::join!(
            skeg_vindex_create(&with_37, &shards, tenant),
            skeg_vindex_create(&with_38, &shards, tenant),
        );
        let winner_l = int(&info_map(&skeg_vindex_info(b"docs", &shards, tenant).await)["l"]);
        let (ok, err) = match (&a, &b) {
            (Frame::Simple(s), Frame::Error(e)) if s == "OK" => (37, e.clone()),
            (Frame::Error(e), Frame::Simple(s)) if s == "OK" => (38, e.clone()),
            other => panic!("one winner and one error: {other:?}"),
        };
        assert_eq!(winner_l, ok, "the index is the winner's");
        let loser = if ok == 37 { 38 } else { 37 };
        assert!(
            err.contains("different l") && err.contains(&format!("expected {loser}, found {ok}")),
            "the loser's error is consistent with the winner: {err}"
        );
    }

    #[tokio::test]
    async fn vindex_list_reports_turboquant_tier() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let created =
            skeg_vindex_create(&args(&["tq2", "64", "tq2", "disk"]), &shards, tenant).await;
        assert!(matches!(created, Frame::Simple(ref s) if s == "OK"));

        let listed = skeg_vindex_list(&shards, tenant).await;
        assert!(matches!(
            listed,
            Frame::Bulk(ref body) if std::str::from_utf8(body).unwrap().contains("kind=tq2")
        ));
    }

    #[tokio::test]
    async fn vindex_list_preserves_turboquant_tier_after_restart() {
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        {
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            let created =
                skeg_vindex_create(&args(&["tq1", "64", "tq1", "disk"]), &shards, tenant).await;
            assert!(matches!(created, Frame::Simple(ref s) if s == "OK"));
        }

        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let listed = skeg_vindex_list(&shards, tenant).await;
        assert!(matches!(
            listed,
            Frame::Bulk(ref body) if std::str::from_utf8(body).unwrap().contains("kind=tq1")
        ));
    }

    async fn fresh_shards() -> (TempDir, ShardSet) {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        (dir, shards)
    }

    #[tokio::test]
    async fn mget_returns_value_per_key_in_order() {
        let (_dir, shards) = fresh_shards().await;
        // Seed two keys; leave the third missing so MGET must produce a
        // Null in that slot while preserving order.
        let _ = kv_set(&args(&["k1", "v1"]), &shards, TenantId::ZERO, None).await;
        let _ = kv_set(&args(&["k3", "v3"]), &shards, TenantId::ZERO, None).await;

        let resp = kv_mget(&args(&["k1", "k2", "k3"]), &shards, TenantId::ZERO, None).await;
        match resp {
            Frame::Array(items) => {
                assert_eq!(items.len(), 3);
                assert!(matches!(items[0], Frame::Bulk(ref b) if &b[..] == b"v1"));
                assert!(matches!(items[1], Frame::Null));
                assert!(matches!(items[2], Frame::Bulk(ref b) if &b[..] == b"v3"));
            }
            other => panic!("expected Array, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mset_then_get_each_key() {
        let (_dir, shards) = fresh_shards().await;
        let resp = kv_mset(
            &args(&["a", "1", "b", "2", "c", "3"]),
            &shards,
            TenantId::ZERO,
            None,
        )
        .await;
        assert!(matches!(resp, Frame::Simple(ref s) if s == "OK"));
        for (k, v) in [("a", "1"), ("b", "2"), ("c", "3")] {
            let r = kv_get(&args(&[k]), &shards, TenantId::ZERO, None).await;
            assert!(matches!(r, Frame::Bulk(ref b) if &b[..] == v.as_bytes()));
        }
    }

    /// A client that keeps sending a refused MSET keeps being refused, and
    /// CROSSSLOT being the ordinary answer must not turn that into one log
    /// line per request. Logged that way, one anonymous connection measured
    /// 36 832 refusals/s = 4.38 MB/s of log, 2.2x the bytes the client sent.
    ///
    /// The counter is asserted as a lower-bounded delta: it is a process-wide
    /// static and this binary runs its tests in parallel, so an equality
    /// would be a claim about every other test as well.
    #[tokio::test]
    async fn a_thousand_refused_msets_move_the_counter_not_the_log() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        // Two keys that route apart, found rather than hard-coded: by their
        // stored form, which is what routes.
        let on =
            |k: &str| crate::shard::shard_for(&skeg_core::keyspace::stored(0, k.as_bytes()), 4);
        let a = (0u32..10_000)
            .map(|i| format!("lga{i}"))
            .find(|k| on(k) == 0)
            .expect("a key on shard 0");
        let b = (0u32..10_000)
            .map(|i| format!("lgb{i}"))
            .find(|k| on(k) == 1)
            .expect("a key on shard 1");

        let (counts, _guard) = crate::admission::capture::counting();
        let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::CrossSlotRefused);
        for _ in 0..1000 {
            let resp = kv_mset(&args(&[&a, "1", &b, "2"]), &shards, TenantId::ZERO, None).await;
            assert!(
                matches!(resp, Frame::Error(ref e) if e.starts_with("CROSSSLOT")),
                "every one of them is refused: {resp:?}"
            );
        }
        let after = skeg_telemetry::counter_value(skeg_telemetry::Counter::CrossSlotRefused);

        assert!(
            after - before >= 1000,
            "the refusals must all be counted (delta {})",
            after - before
        );
        assert!(
            counts.warns() <= 1,
            "1000 refused MSETs produced {} warn lines. One per kind per \
             window is the bound; the counter above is the volume",
            counts.warns()
        );
        assert!(
            counts.debugs() >= 1000,
            "every refusal is still logged at debug ({} lines)",
            counts.debugs()
        );
    }

    #[tokio::test]
    async fn mset_rejects_odd_arity() {
        let (_dir, shards) = fresh_shards().await;
        let resp = kv_mset(&args(&["k1", "v1", "k2"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(resp, Frame::Error(ref e) if e.contains("wrong number")));
    }

    // Raw f32-LE bytes, the on-wire vector encoding parse_vector expects.
    fn vec_arg(v: &[f32]) -> Bytes {
        Bytes::from(v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
    }

    // End-to-end through the RESP3 handlers: VSET ... PAYLOAD then
    // VSEARCH ... WITHPAYLOAD returns the blob (the surface is callable, not
    // just documented). Also covers the keyword-typo rejection.
    #[tokio::test]
    async fn vset_payload_then_vsearch_withpayload() {
        let (_dir, shards) = fresh_shards().await;
        let t = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0]);

        // Flat, direct: not what this test is about, and flat is
        // Rust-internal only now (`SKEG.VINDEX.CREATE` refuses it).
        shards.vindex_create("idx", 2, 0, 0).await.unwrap();

        let set = skeg_vset(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"1"),
                q.clone(),
                Bytes::from_static(b"PAYLOAD"),
                Bytes::from_static(b"hello"),
            ],
            &shards,
            t,
            None,
        )
        .await;
        assert!(matches!(set, Frame::Simple(ref s) if s == "OK"));

        let resp = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"5"),
                Bytes::from_static(b"0"),
                q.clone(),
                Bytes::from_static(b"WITHPAYLOAD"),
            ],
            &shards,
            t,
        )
        .await;
        match resp {
            // One hit, encoded as an [id, score, payload] triple.
            Frame::Array(items) => {
                assert_eq!(items.len(), 3);
                assert!(matches!(items[0], Frame::Bulk(ref b) if &b[..] == b"1"));
                assert!(matches!(items[1], Frame::Double(_)));
                assert!(matches!(items[2], Frame::Bulk(ref b) if &b[..] == b"hello"));
            }
            other => panic!("expected Array triple, got {other:?}"),
        }

        // Without WITHPAYLOAD: flat [id, score] pair, no payload slot.
        let plain = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"5"),
                Bytes::from_static(b"0"),
                q.clone(),
            ],
            &shards,
            t,
        )
        .await;
        assert!(matches!(plain, Frame::Array(ref items) if items.len() == 2));

        // A mistyped trailing keyword is rejected, not silently ignored.
        let bad = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"5"),
                Bytes::from_static(b"0"),
                q,
                Bytes::from_static(b"NOPE"),
            ],
            &shards,
            t,
        )
        .await;
        assert!(matches!(bad, Frame::Error(_)));
    }

    // End-to-end through the RESP3 handler: VSET ... PAYLOAD then
    // VSEARCH ... FILTER returns only the matching ids (surface is callable).
    #[tokio::test]
    async fn vsearch_filter_selects_matching_ids() {
        let (_dir, shards) = fresh_shards().await;
        let t = TenantId::ZERO;
        // Flat, direct: not what this test is about, and flat is
        // Rust-internal only now (`SKEG.VINDEX.CREATE` refuses it).
        shards.vindex_create("idx", 2, 0, 0).await.unwrap();

        for (id, who) in [("1", "user=bob"), ("2", "user=alice"), ("3", "user=alice")] {
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"idx"),
                    Bytes::copy_from_slice(id.as_bytes()),
                    vec_arg(&[1.0, 0.0]),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::copy_from_slice(who.as_bytes()),
                ],
                &shards,
                t,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"));
        }

        let resp = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"10"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0]),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"user = alice"),
            ],
            &shards,
            t,
        )
        .await;
        match resp {
            // Two alice hits as [id, score] pairs; bob's id 1 excluded.
            Frame::Array(items) => {
                assert_eq!(items.len(), 4);
                let ids: Vec<&[u8]> = items
                    .iter()
                    .step_by(2)
                    .map(|f| match f {
                        Frame::Bulk(b) => &b[..],
                        other => panic!("expected id bulk, got {other:?}"),
                    })
                    .collect();
                assert!(ids.contains(&&b"2"[..]) && ids.contains(&&b"3"[..]));
                assert!(!ids.contains(&&b"1"[..]), "bob's id 1 must be filtered out");
            }
            other => panic!("expected Array, got {other:?}"),
        }

        // A malformed filter is a clean error, not a panic.
        let bad = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"10"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0]),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"user =="),
            ],
            &shards,
            t,
        )
        .await;
        assert!(matches!(bad, Frame::Error(ref e) if e.contains("bad FILTER")));
    }

    #[tokio::test]
    async fn append_creates_then_accumulates_and_returns_length() {
        let (_dir, shards) = fresh_shards().await;
        // Absent key: APPEND creates it, returns its length.
        let r = kv_append(&args(&["doc"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(r, Frame::Error(_)), "APPEND needs a value arg");

        let r = kv_append(&args(&["doc", "ab"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(r, Frame::Integer(2)), "new length after create");
        let r = kv_append(&args(&["doc", "cde"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(r, Frame::Integer(5)), "new length after append");

        let g = kv_get(&args(&["doc"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(g, Frame::Bulk(ref b) if &b[..] == b"abcde"));
    }

    #[tokio::test]
    async fn incr_starts_at_one_for_missing_key() {
        let (_dir, shards) = fresh_shards().await;
        let resp = kv_incr_by(&args(&["counter"]), &shards, 1, TenantId::ZERO).await;
        assert!(matches!(resp, Frame::Integer(1)));
        // Stored as a UTF-8 integer, GET-readable.
        let g = kv_get(&args(&["counter"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(g, Frame::Bulk(ref b) if &b[..] == b"1"));
    }

    #[tokio::test]
    async fn incr_decr_round_trip() {
        let (_dir, shards) = fresh_shards().await;
        for _ in 0..5 {
            let _ = kv_incr_by(&args(&["c"]), &shards, 1, TenantId::ZERO).await;
        }
        let r = kv_incr_by(&args(&["c"]), &shards, -1, TenantId::ZERO).await;
        assert!(matches!(r, Frame::Integer(4)));
    }

    #[tokio::test]
    async fn incrby_applies_signed_delta() {
        let (_dir, shards) = fresh_shards().await;
        let key = Bytes::from_static(b"c");
        let r = kv_incrby_apply(&key, 42, &shards, TenantId::ZERO).await;
        assert!(matches!(r, Frame::Integer(42)));
        let r = kv_incrby_apply(&key, -10, &shards, TenantId::ZERO).await;
        assert!(matches!(r, Frame::Integer(32)));
    }

    #[tokio::test]
    async fn incr_rejects_non_integer_value() {
        let (_dir, shards) = fresh_shards().await;
        let _ = kv_set(
            &args(&["bad", "not-a-number"]),
            &shards,
            TenantId::ZERO,
            None,
        )
        .await;
        let r = kv_incr_by(&args(&["bad"]), &shards, 1, TenantId::ZERO).await;
        assert!(matches!(r, Frame::Error(ref e) if e.contains("not an integer")));
    }

    #[tokio::test]
    async fn incr_rejects_overflow() {
        let (_dir, shards) = fresh_shards().await;
        let max = i64::MAX.to_string();
        let _ = kv_set(&args(&["big", &max]), &shards, TenantId::ZERO, None).await;
        let r = kv_incr_by(&args(&["big"]), &shards, 1, TenantId::ZERO).await;
        assert!(
            matches!(r, Frame::Error(ref e) if e == "ERR [INTEGER_OVERFLOW] increment or decrement would overflow"),
            "{r:?}"
        );
        let kept = kv_get(&args(&["big"]), &shards, TenantId::ZERO, None).await;
        assert!(
            matches!(kept, Frame::Bulk(ref b) if b.as_ref() == max.as_bytes()),
            "{kept:?}"
        );
    }

    #[tokio::test]
    async fn skeg_stats_returns_a_bulk_summary() {
        let (_dir, shards) = fresh_shards().await;
        let resp = skeg_stats(&shards).await;
        match resp {
            Frame::Bulk(b) => {
                let s = std::str::from_utf8(&b).unwrap();
                assert!(s.contains("cache_bytes="));
                assert!(s.contains("evictions="));
                assert!(s.contains("n_keys="));
                assert!(s.contains("budget="));
            }
            other => panic!("expected Bulk, got {other:?}"),
        }
    }

    #[test]
    fn skeg_namespace_rejects_unknown_verb() {
        // Unknown `SKEG.*` verbs come through the parser as `Unknown` and the
        // dispatcher emits the legacy `ERR unknown command 'SKEG.<verb>'`.
        let resp = unknown_command("SKEG.WHATEVER");
        assert!(matches!(resp, Frame::Error(ref e) if e.contains("'SKEG.WHATEVER'")));
    }

    #[tokio::test]
    async fn skeg_whoami_reports_zero_when_anonymous() {
        // No tenant context wired in: WHOAMI must say single-tenant + ZERO.
        let f = skeg_whoami(TenantId::ZERO, false);
        match f {
            Frame::Bulk(b) => {
                let s = std::str::from_utf8(&b).unwrap();
                assert!(s.contains("tenant=00000000000000000000000000000000"));
                assert!(s.contains("mode=single-tenant"));
            }
            other => panic!("expected Bulk, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn skeg_whoami_reports_resolved_tenant() {
        let alice = tid_from_name("alice");
        let f = skeg_whoami(alice, true);
        match f {
            Frame::Bulk(b) => {
                let s = std::str::from_utf8(&b).unwrap();
                assert!(s.contains(&format!("tenant={alice}")));
                assert!(s.contains("mode=tenant-aware"));
            }
            other => panic!("expected Bulk, got {other:?}"),
        }
    }

    /// One slot per named key, across shards: in the order asked, a key named
    /// twice answered twice, each read under the asking tenant's own keys.
    #[tokio::test]
    async fn mget_keeps_order_and_duplicates_within_the_tenant() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        let alice = tid_from_name("alice");
        let bob = tid_from_name("bob");
        for i in 0..16 {
            let key = format!("k{i}");
            let _ = kv_set(&args(&[&key, &format!("alice-{i}")]), &shards, alice, None).await;
            if i % 2 == 0 {
                let _ = kv_set(&args(&[&key, &format!("bob-{i}")]), &shards, bob, None).await;
            }
        }
        // Descending, the absent key in the middle, every key named twice.
        let mut ask: Vec<String> = (0..16).rev().map(|i| format!("k{i}")).collect();
        ask.insert(8, "absent".to_owned());
        ask.extend(ask.clone());
        let asked: Vec<&str> = ask.iter().map(String::as_str).collect();

        let expect = |owner: &str, holds: &dyn Fn(usize) -> bool| -> Vec<Option<String>> {
            ask.iter()
                .map(|key| {
                    let i: usize = key.strip_prefix('k')?.parse().ok()?;
                    holds(i).then(|| format!("{owner}-{i}"))
                })
                .collect()
        };
        let slots = |frame: Frame| -> Vec<Option<String>> {
            let Frame::Array(items) = frame else {
                panic!("expected Array, got {frame:?}")
            };
            items
                .into_iter()
                .map(|item| match item {
                    Frame::Bulk(b) => Some(String::from_utf8(b.to_vec()).unwrap()),
                    Frame::Null => None,
                    other => panic!("expected Bulk or Null, got {other:?}"),
                })
                .collect()
        };
        let check = |who: &str, got: Vec<Option<String>>, want: Vec<Option<String>>| {
            assert_eq!(got.len(), want.len(), "{who}: one slot per named key");
            let sorted = |mut slots: Vec<Option<String>>| {
                slots.sort();
                slots
            };
            assert_eq!(
                sorted(got.clone()),
                sorted(want.clone()),
                "{who}: values under this tenant's keys"
            );
            assert_eq!(got, want, "{who}: in the order asked");
        };
        check(
            "alice",
            slots(kv_mget(&args(&asked), &shards, alice, None).await),
            expect("alice", &|_| true),
        );
        check(
            "bob",
            slots(kv_mget(&args(&asked), &shards, bob, None).await),
            expect("bob", &|i| i % 2 == 0),
        );
        check(
            "anonymous",
            slots(kv_mget(&args(&asked), &shards, TenantId::ZERO, None).await),
            vec![None; ask.len()],
        );
    }

    #[tokio::test]
    async fn scoped_keys_isolate_two_tenants() {
        // Same logical key "k" written by alice and bob must not collide
        // on disk: scope_key prefixes with the tenant id, so each lands
        // in a distinct entry in the shard.
        let (_dir, shards) = fresh_shards().await;
        let alice = tid_from_name("alice");
        let bob = tid_from_name("bob");

        let _ = kv_set(&args(&["k", "alice-value"]), &shards, alice, None).await;
        let _ = kv_set(&args(&["k", "bob-value"]), &shards, bob, None).await;

        let r_alice = kv_get(&args(&["k"]), &shards, alice, None).await;
        assert!(matches!(r_alice, Frame::Bulk(ref b) if &b[..] == b"alice-value"));
        let r_bob = kv_get(&args(&["k"]), &shards, bob, None).await;
        assert!(matches!(r_bob, Frame::Bulk(ref b) if &b[..] == b"bob-value"));

        // And the anonymous (ZERO) view must not see either: ZERO writes
        // are unprefixed and the scoped writes carry a non-zero prefix.
        let r_anon = kv_get(&args(&["k"]), &shards, TenantId::ZERO, None).await;
        assert!(matches!(r_anon, Frame::Null));
    }

    #[tokio::test]
    async fn tenant_del_only_affects_own_namespace() {
        let (_dir, shards) = fresh_shards().await;
        let alice = tid_from_name("alice");
        let bob = tid_from_name("bob");
        let _ = kv_set(&args(&["k", "av"]), &shards, alice, None).await;
        let _ = kv_set(&args(&["k", "bv"]), &shards, bob, None).await;

        // Alice deletes her own "k"; Bob's "k" must survive.
        let d = kv_del(&args(&["k"]), &shards, alice).await;
        assert!(matches!(d, Frame::Integer(1)));
        let r_bob = kv_get(&args(&["k"]), &shards, bob, None).await;
        assert!(matches!(r_bob, Frame::Bulk(ref b) if &b[..] == b"bv"));
        let r_alice = kv_get(&args(&["k"]), &shards, alice, None).await;
        assert!(matches!(r_alice, Frame::Null));
    }

    #[tokio::test]
    async fn tenant_incr_counters_are_isolated() {
        // Two tenants both incrementing the same logical key: counters
        // must advance independently.
        let (_dir, shards) = fresh_shards().await;
        let alice = tid_from_name("alice");
        let bob = tid_from_name("bob");

        for _ in 0..3 {
            let _ = kv_incr_by(&args(&["hits"]), &shards, 1, alice).await;
        }
        for _ in 0..5 {
            let _ = kv_incr_by(&args(&["hits"]), &shards, 1, bob).await;
        }
        let r = kv_get(&args(&["hits"]), &shards, alice, None).await;
        assert!(matches!(r, Frame::Bulk(ref b) if &b[..] == b"3"));
        let r = kv_get(&args(&["hits"]), &shards, bob, None).await;
        assert!(matches!(r, Frame::Bulk(ref b) if &b[..] == b"5"));
    }

    #[tokio::test]
    async fn vindex_create_refuses_a_name_carrying_the_scope_separator() {
        // The RESP3 door. `scope_vindex_or_reject` refuses `::` before it
        // scopes, so an anonymous connection cannot hand-write the prefix that
        // makes a key read as another tenant's.
        let (_dir, shards) = fresh_shards().await;
        let victim = tid_from_name("victim");
        let squat = format!("{victim}::x");

        let f = skeg_vindex_create(
            &args(&[&squat, "8", "int8", "disk"]),
            &shards,
            TenantId::ZERO,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("must not contain '::'")),
            "expected a refusal naming the separator, got {f:?}"
        );
        let rows = shards.vindex_list().await.unwrap();
        assert!(
            !rows.iter().any(|r| r.name == squat),
            "the refused name must not exist: {rows:?}"
        );
    }

    /// The backend/persistence contract, in the form the wire states it:
    /// which combinations are accepted, which are refused, and why each
    /// refusal is a refusal rather than a default. A default here is the
    /// dangerous kind - the one a client would assume is durable.
    #[tokio::test]
    async fn vindex_create_states_backend_and_persistence_separately() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;

        // Accepted: the ephemeral flat index, said out loud.
        let created = skeg_vindex_create(
            &args(&[
                "eph",
                "4",
                "KIND",
                "tq2",
                "BACKEND",
                "flat",
                "PERSISTENCE",
                "ephemeral",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );

        // Accepted and unchanged: disk, with or without the new keyword.
        for form in [
            vec!["d1", "4", "KIND", "tq2", "BACKEND", "disk"],
            vec![
                "d2",
                "4",
                "KIND",
                "tq2",
                "BACKEND",
                "disk",
                "PERSISTENCE",
                "durable",
            ],
            vec!["d3", "4", "tq2", "disk"],
        ] {
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{form:?}: {created:?}"
            );
        }

        // Refused, each for its own stated reason.
        let refused: Vec<(&str, Vec<&str>, &str)> = vec![
            (
                "flat without a persistence",
                vec!["r1", "4", "BACKEND", "flat"],
                "requires PERSISTENCE",
            ),
            (
                "flat in the positional form, which cannot say it",
                vec!["r2", "4", "tq2", "flat"],
                "keyword form",
            ),
            (
                "durable flat, not offered",
                vec!["r3", "4", "BACKEND", "flat", "PERSISTENCE", "durable"],
                "a flat index is ephemeral",
            ),
            (
                "ephemeral disk, not offered",
                vec!["r4", "4", "BACKEND", "disk", "PERSISTENCE", "ephemeral"],
                "not offered",
            ),
            (
                "unknown persistence",
                vec!["r5", "4", "BACKEND", "flat", "PERSISTENCE", "maybe"],
                "unknown persistence",
            ),
            (
                "persistence twice",
                vec![
                    "r6",
                    "4",
                    "BACKEND",
                    "flat",
                    "PERSISTENCE",
                    "ephemeral",
                    "PERSISTENCE",
                    "ephemeral",
                ],
                "twice",
            ),
        ];
        for (case, form, names) in refused {
            let reply = skeg_vindex_create(&args(&form), &shards, tenant).await;
            let Frame::Error(message) = reply else {
                panic!("{case}: must be refused, got {reply:?}");
            };
            assert!(
                message.contains(names),
                "{case}: the refusal must name the problem, got: {message}"
            );
        }
        let rows = shards.vindex_list().await.unwrap();
        for refused_name in ["r1", "r2", "r3", "r4", "r5", "r6"] {
            assert!(
                !rows.iter().any(|r| r.name == refused_name),
                "{refused_name}: a refused create must leave no index"
            );
        }
    }

    /// No silent downgrade: what comes back describes what was asked for,
    /// and an ephemeral index is not quietly made durable (nor the reverse)
    /// to fit a single flag.
    #[tokio::test]
    async fn an_ephemeral_flat_index_is_reported_as_what_it_is() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        for (name, form, backend, persistence) in [
            (
                "eph",
                vec![
                    "eph",
                    "4",
                    "KIND",
                    "tq2",
                    "BACKEND",
                    "flat",
                    "PERSISTENCE",
                    "ephemeral",
                ],
                "flat",
                "ephemeral",
            ),
            (
                "dur",
                vec!["dur", "4", "KIND", "tq2", "BACKEND", "disk"],
                "disk",
                "durable",
            ),
        ] {
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{form:?}: {created:?}"
            );
            let info = info_map(&skeg_vindex_info(name.as_bytes(), &shards, tenant).await);
            assert_eq!(text(&info["backend"]), backend, "{name}: backend");
            assert_eq!(
                text(&info["persistence"]),
                persistence,
                "{name}: persistence"
            );
        }
    }

    #[tokio::test]
    async fn tenant_zero_cannot_squat_the_name_another_tenant_would_use() {
        // Name squatting on its own: even without the erase,
        // creating `<hex of B>::x` on tenant 0 took the map key B's own `x`
        // would occupy, and B's create then failed with "already exists". The
        // refusal has to leave B's create working.
        let (_dir, shards) = fresh_shards().await;
        let victim = tid_from_name("victim");

        let squatted = skeg_vindex_create(
            &args(&[&format!("{victim}::x"), "8", "int8", "disk"]),
            &shards,
            TenantId::ZERO,
        )
        .await;
        assert!(
            matches!(squatted, Frame::Error(_)),
            "tenant 0 must not reach tenant B's namespace"
        );

        let mine = skeg_vindex_create(&args(&["x", "8", "int8", "disk"]), &shards, victim).await;
        assert!(
            matches!(&mine, Frame::Simple(s) if s == "OK"),
            "the victim's own create must still succeed, got {mine:?}"
        );
    }

    #[tokio::test]
    async fn a_tenant_scoped_index_reopens_with_its_payloads_findable() {
        // `warm_payload_indexes` reads each recovered vindex's blobs with the
        // tenant it takes from the map key, then marks the index loaded either
        // way. Warmed under the wrong tenant it reads zero blobs and still
        // marks it loaded, so every filtered search for that tenant comes back
        // empty, in silence. Tenant 0 is the one case where the scoped and the
        // bare name coincide - which is exactly why this shape needs a test of
        // its own.
        let dir = TempDir::new().unwrap();
        let t = tid_from_name("warm");
        let q = vec_arg(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        {
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            let created =
                skeg_vindex_create(&args(&["idx", "8", "int8", "disk"]), &shards, t).await;
            assert!(matches!(&created, Frame::Simple(s) if s == "OK"));
            for (id, who) in [("1", "user=bob"), ("2", "user=alice")] {
                let set = skeg_vset(
                    &[
                        Bytes::from_static(b"idx"),
                        Bytes::copy_from_slice(id.as_bytes()),
                        q.clone(),
                        Bytes::from_static(b"PAYLOAD"),
                        Bytes::copy_from_slice(who.as_bytes()),
                    ],
                    &shards,
                    t,
                    None,
                )
                .await;
                assert!(matches!(&set, Frame::Simple(s) if s == "OK"));
            }
            shards.write_snapshot_and_payload_indexes().await;
        }

        // Reopen: recovery warms the payload index inside the readiness
        // barrier, before this search runs.
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let resp = skeg_vsearch(
            &[
                Bytes::from_static(b"idx"),
                Bytes::from_static(b"10"),
                Bytes::from_static(b"0"),
                q,
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"user = alice"),
            ],
            &shards,
            t,
        )
        .await;
        match resp {
            Frame::Array(items) => {
                assert_eq!(
                    items.len(),
                    2,
                    "one [id, score] pair for alice; an empty answer here is the \
                     silent-miss bug: {items:?}"
                );
                assert!(matches!(&items[0], Frame::Bulk(b) if &b[..] == b"2"));
            }
            other => panic!("expected one filtered hit, got {other:?}"),
        }
    }

    // ── SKEG.VSEARCH ... EXPLAIN ─────────────────────────────────────────

    /// An index with three payloaded rows, `L 37` on disk, on the given
    /// backend. `backend == "flat"` bypasses the wire, which refuses it
    /// (see `docs_with_rows`): this fixture still needs one to exercise
    /// EXPLAIN on a flat index.
    async fn explain_fixture(backend: &str) -> (TempDir, ShardSet) {
        explain_fixture_named(backend, "docs").await
    }

    async fn explain_fixture_named(backend: &str, name: &str) -> (TempDir, ShardSet) {
        let (dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        if backend == "flat" {
            shards
                .vindex_create(name, 4, DEFAULT_KIND_TQ2, 0)
                .await
                .unwrap();
        } else {
            let form = vec![name, "4", "KIND", "tq2", "BACKEND", backend, "L", "37"];
            let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
            assert!(
                matches!(created, Frame::Simple(ref s) if s == "OK"),
                "{created:?}"
            );
        }
        for (id, payload) in [
            (1, "lang=en topic=db"),
            (2, "lang=it topic=db"),
            (3, "lang=en"),
        ] {
            let set = skeg_vset(
                &[
                    Bytes::from(name.to_owned()),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                    Bytes::from_static(b"PAYLOAD"),
                    Bytes::from(payload),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        }
        (dir, shards)
    }

    /// The two halves of an EXPLAIN reply: the hits and the text.
    fn split_explain(reply: &Frame) -> (&Frame, String) {
        let Frame::Array(parts) = reply else {
            panic!("EXPLAIN answers an Array of two, got {reply:?}");
        };
        assert_eq!(parts.len(), 2, "hits and the text: {parts:?}");
        let Frame::Bulk(text) = &parts[1] else {
            panic!("the text is a Bulk string, got {:?}", parts[1]);
        };
        (&parts[0], String::from_utf8(text.to_vec()).unwrap())
    }

    #[tokio::test]
    async fn explain_returns_the_same_hits_as_the_query_without_it() {
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
        let forms: [Vec<Bytes>; 3] = [
            vec![
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                q.clone(),
            ],
            vec![
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                q.clone(),
                Bytes::from_static(b"WITHPAYLOAD"),
            ],
            vec![
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                q.clone(),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
                Bytes::from_static(b"WITHPAYLOAD"),
            ],
        ];
        for form in &forms {
            let plain = skeg_vsearch(form, &shards, tenant).await;
            assert!(matches!(plain, Frame::Array(_)), "{plain:?}");
            let mut with = form.clone();
            with.push(Bytes::from_static(b"EXPLAIN"));
            let explained = skeg_vsearch(&with, &shards, tenant).await;
            let (hits, text) = split_explain(&explained);
            assert_eq!(*hits, plain, "the hits are the query's own: {text}");
            assert!(
                text.starts_with("skeg explain v0 (unstable"),
                "the first line declares the text unstable: {text}"
            );
        }
    }

    #[tokio::test]
    async fn explain_says_which_l_the_walk_used_and_why() {
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
        let form = |l: &'static str| {
            vec![
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(l.as_bytes()),
                q.clone(),
                Bytes::from_static(b"EXPLAIN"),
            ]
        };
        let (_, by_default) = split_explain(&skeg_vsearch(&form("0"), &shards, tenant).await);
        assert!(by_default.contains(" l 37 (index default)"), "{by_default}");
        let (_, explicit) = split_explain(&skeg_vsearch(&form("50"), &shards, tenant).await);
        assert!(explicit.contains(" l 50 "), "{explicit}");
        assert!(!explicit.contains("(index default)"), "{explicit}");
        let (_, clamped) = split_explain(&skeg_vsearch(&form("9000"), &shards, tenant).await);
        assert!(clamped.contains(" l 8192 (clamped)"), "{clamped}");
    }

    #[tokio::test]
    async fn explain_names_the_plan_and_the_match_set_of_a_filter() {
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let (_, text) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"0"),
                    vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                    Bytes::from_static(b"FILTER"),
                    Bytes::from_static(b"lang=en"),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(
            text.contains("filter matched 2 of 3 (66.7%) bytes 16 plan exact-scan"),
            "{text}"
        );
        assert!(text.contains("index docs kind tq2 backend disk"), "{text}");
        assert!(text.contains("shards 1"), "{text}");
        assert!(text.contains("\ntotal:\n"), "{text}");
        assert!(text.contains(" wall "), "{text}");
    }

    #[tokio::test]
    async fn explain_on_a_flat_index_has_no_walk_no_filter_line_and_no_l() {
        let (_dir, shards) = explain_fixture("flat").await;
        let tenant = TenantId::ZERO;
        let (_, text) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"0"),
                    vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(text.contains("backend flat"), "{text}");
        assert!(text.contains("plan flat-scan"), "{text}");
        assert!(
            !text.contains("\n  walk "),
            "a flat index has no walk: {text}"
        );
        assert!(
            !text.contains("\n  filter "),
            "no FILTER, no filter line: {text}"
        );
        assert!(
            !text.contains("(index default)"),
            "L does not apply to flat: {text}"
        );
    }

    #[tokio::test]
    async fn explain_twice_or_before_an_unknown_argument_is_refused_before_any_shard() {
        // No index named `nope` exists: a refusal that reached a shard would
        // say "not found" instead of naming the argument.
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0, 0.0, 0.0]);
        let twice = skeg_vsearch(
            &[
                Bytes::from_static(b"nope"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                q.clone(),
                Bytes::from_static(b"EXPLAIN"),
                Bytes::from_static(b"EXPLAIN"),
            ],
            &shards,
            tenant,
        )
        .await;
        let Frame::Error(message) = twice else {
            panic!("EXPLAIN twice must be refused, got {twice:?}");
        };
        assert!(
            message.contains("EXPLAIN") && message.contains("twice"),
            "{message}"
        );
        assert!(
            !message.contains("not found"),
            "refused before the shards: {message}"
        );
        let unknown = skeg_vsearch(
            &[
                Bytes::from_static(b"nope"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                q,
                Bytes::from_static(b"EXPLAIN"),
                Bytes::from_static(b"VERBOSE"),
            ],
            &shards,
            tenant,
        )
        .await;
        let Frame::Error(message) = unknown else {
            panic!("an unknown argument must be refused, got {unknown:?}");
        };
        assert!(message.contains("VERBOSE"), "{message}");
        assert!(
            !message.contains("not found"),
            "refused before the shards: {message}"
        );
    }

    #[tokio::test]
    async fn explain_on_a_filtered_search_does_not_claim_an_l() {
        // Reported: the filtered path ignores l_search, yet the
        // text said "l 8192 (clamped)" during an exact-scan. No walk, no L.
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let (_, text) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"9000"),
                    vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                    Bytes::from_static(b"FILTER"),
                    Bytes::from_static(b"lang=en"),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(text.contains("plan exact-scan"), "{text}");
        assert!(!text.contains(" l "), "a scan uses no L: {text}");
        assert!(!text.contains("(clamped)"), "{text}");
        assert!(!text.contains("(index default)"), "{text}");
    }

    #[test]
    fn explain_render_claims_no_l_on_an_ivf_route_and_no_payload_unless_attached() {
        // The route is the other plan with no walk; a 14k-row fixture is
        // the engine's test, the renderer is exercised on its input.
        use crate::shard::{FilterStats, SearchBackend, SearchExplain, ShardSearchStats};
        use skeg_vector::{SearchPlan, SearchStats};
        let engine = SearchStats {
            plan: SearchPlan::IvfRoute,
            candidates: 4096,
            rerank_budget: 80,
            rerank_reads: 80,
            l_effective: 37,
            ..SearchStats::default()
        };
        let shard = ShardSearchStats {
            kind: 2,
            backend: SearchBackend::Disk,
            l_index: 37,
            l_used: None,
            k_used: 10,
            rows: 14_000,
            engine: Some(engine),
            payload_index_ns: None,
            filter: Some(FilterStats {
                matched: 14_000,
                eval_ns: 400_000,
            }),
            payload_ns: None,
        };
        let explained = SearchExplain {
            shards: vec![(0, shard)],
            merge_ns: 50_000,
            wall_ns: 5_000_000,
            probe: Default::default(),
        };
        let text = render_explain("docs", 9000, &explained, Duration::from_millis(6));
        assert!(text.contains("plan ivf-route shortlist 4096"), "{text}");
        assert!(!text.contains(" l "), "a route uses no L: {text}");
        assert!(
            !text.contains("payload"),
            "no WITHPAYLOAD, no payload phase: {text}"
        );
        let attached = SearchExplain {
            shards: vec![(
                0,
                ShardSearchStats {
                    payload_ns: Some(120_000),
                    ..shard
                },
            )],
            ..explained
        };
        let text = render_explain("docs", 9000, &attached, Duration::from_millis(6));
        assert!(
            text.contains("  time filter 0.40ms scan 0.00ms rerank 0.00ms payload 0.12ms\n"),
            "no delta phase on a route: {text}"
        );
        assert!(
            text.contains(" payload 0.12ms merge 0.05ms wall 6.00ms\n"),
            "{text}"
        );
    }

    #[test]
    fn explain_shows_what_a_routed_search_paid_to_prove_presence() {
        use crate::shard::{ProbeCost, SearchBackend, SearchExplain, ShardSearchStats};
        use skeg_vector::SearchStats;
        // A routed search asks every shard for its copy's
        // identity before serving; that round trip is a phase of the search
        // and appears in the totals line. A full fan-out has no probe and
        // no line for it.
        let shard = ShardSearchStats {
            kind: 2,
            backend: SearchBackend::Disk,
            l_index: 37,
            l_used: Some(37),
            k_used: 10,
            rows: 14_000,
            engine: Some(SearchStats::default()),
            payload_index_ns: None,
            filter: None,
            payload_ns: None,
        };
        let routed = SearchExplain {
            shards: vec![(1, shard)],
            merge_ns: 50_000,
            wall_ns: 5_000_000,
            probe: ProbeCost {
                shards: 8,
                ns: 1_200_000,
            },
        };
        let text = render_explain("docs", 9000, &routed, Duration::from_millis(6));
        assert!(
            text.contains(" probe 8 shards 1.20ms merge 0.05ms wall 6.00ms\n"),
            "{text}"
        );
        let fan_out = SearchExplain {
            probe: ProbeCost::default(),
            ..routed
        };
        let text = render_explain("docs", 9000, &fan_out, Duration::from_millis(6));
        assert!(!text.contains("probe"), "{text}");
    }

    #[tokio::test]
    async fn explain_reports_the_payload_phase_only_with_withpayload() {
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
        let plain = vec![
            Bytes::from_static(b"docs"),
            Bytes::from_static(b"3"),
            Bytes::from_static(b"0"),
            q.clone(),
            Bytes::from_static(b"EXPLAIN"),
        ];
        let (_, without) = split_explain(&skeg_vsearch(&plain, &shards, tenant).await);
        assert!(!without.contains("payload"), "{without}");
        let mut with = plain.clone();
        with.insert(4, Bytes::from_static(b"WITHPAYLOAD"));
        let (_, attached) = split_explain(&skeg_vsearch(&with, &shards, tenant).await);
        assert_eq!(
            attached.matches(" payload ").count(),
            2,
            "one per shard and one in the total: {attached}"
        );
    }

    #[tokio::test]
    async fn explain_profiles_a_flat_scan_with_its_rows_and_its_time() {
        // Reported: the flat backend had a plan name and nothing
        // else. A scan has a size and a duration.
        let (_dir, shards) = explain_fixture("flat").await;
        let tenant = TenantId::ZERO;
        let (_, text) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"0"),
                    vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(text.contains("  scan rows 3 plan flat-scan\n"), "{text}");
        assert!(text.contains("  time scan "), "{text}");
        assert!(text.contains("  rerank cosines 3 width "), "{text}");
        assert!(!text.contains("reads"), "in RAM, not disk reads: {text}");
        assert!(text.contains(" rerank "), "{text}");
        let total = text.split("total:\n").nth(1).expect("a total");
        assert!(
            total.contains(" candidates 3 rerank_cosines 3\n"),
            "{total}"
        );
        assert!(
            total.contains("  time candidates ") && total.contains(" rerank "),
            "{total}"
        );
    }
    // FLAT_EXACT_TEST_ANCHOR

    /// The phase words EXPLAIN may only print for a phase that ran.
    fn phases_claimed(text: &str) -> Vec<&'static str> {
        [
            "\n  walk ",
            "\n  scan ",
            "\n  rerank ",
            " delta ",
            " candidates ",
            " visited ",
            " l ",
        ]
        .into_iter()
        .filter(|p| text.contains(p))
        .collect()
    }

    #[tokio::test]
    async fn explain_claims_no_phase_when_nothing_ran() {
        // Reported: an empty index, a k of zero and a filter
        // with no match printed walk/scan, rerank, candidates and times.
        let tenant = TenantId::ZERO;
        for backend in ["disk", "flat"] {
            let (_dir, shards) = fresh_shards().await;
            if backend == "flat" {
                // Rust-internal only now (`SKEG.VINDEX.CREATE` refuses it).
                shards
                    .vindex_create("empty", 4, DEFAULT_KIND_TQ2, 0)
                    .await
                    .unwrap();
            } else {
                let form = vec!["empty", "4", "KIND", "tq2", "BACKEND", backend];
                let created = skeg_vindex_create(&args(&form), &shards, tenant).await;
                assert!(
                    matches!(created, Frame::Simple(ref s) if s == "OK"),
                    "{created:?}"
                );
            }
            let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
            let search = |name: &'static str, k: &'static str, filter: Option<&'static str>| {
                let mut a = vec![
                    Bytes::from_static(name.as_bytes()),
                    Bytes::from_static(k.as_bytes()),
                    Bytes::from_static(b"0"),
                    q.clone(),
                ];
                if let Some(f) = filter {
                    a.push(Bytes::from_static(b"FILTER"));
                    a.push(Bytes::from_static(f.as_bytes()));
                }
                a.push(Bytes::from_static(b"EXPLAIN"));
                a
            };
            let (_, text) =
                split_explain(&skeg_vsearch(&search("empty", "3", None), &shards, tenant).await);
            assert!(
                text.contains("nothing ran"),
                "{backend} empty index: {text}"
            );
            assert!(
                phases_claimed(&text).is_empty(),
                "{backend} empty index: {text}"
            );

            let (_dir2, shards) = explain_fixture(backend).await;
            let (_, text) =
                split_explain(&skeg_vsearch(&search("docs", "0", None), &shards, tenant).await);
            assert!(text.contains("nothing ran"), "{backend} k 0: {text}");
            assert!(phases_claimed(&text).is_empty(), "{backend} k 0: {text}");

            let (_, text) = split_explain(
                &skeg_vsearch(&search("docs", "3", Some("lang=fr")), &shards, tenant).await,
            );
            // The filter ran and was timed, so this is
            // not "nothing ran"; the search after it was skipped.
            assert!(
                text.contains("filter matched 0 of 3"),
                "{backend} no match: {text}"
            );
            assert!(
                text.contains("  search skipped"),
                "{backend} no match: {text}"
            );
            assert!(!text.contains("nothing ran"), "{backend} no match: {text}");
            assert!(
                text.contains("  time filter "),
                "{backend} no match: {text}"
            );
            assert!(
                phases_claimed(&text).is_empty(),
                "{backend} no match: {text}"
            );

            let (_, text) = split_explain(
                &skeg_vsearch(&search("docs", "0", Some("lang=en")), &shards, tenant).await,
            );
            assert!(
                text.contains("nothing ran"),
                "{backend} k 0 filtered: {text}"
            );
            assert!(
                phases_claimed(&text).is_empty(),
                "{backend} k 0 filtered: {text}"
            );
        }
    }

    #[tokio::test]
    async fn explain_does_not_load_the_payload_index_for_k_zero_and_reports_the_load_when_it_pays_it()
     {
        // A filtered search rebuilt the whole
        // payload index (O(rows), every blob) before `search_vindex` could
        // return "nothing ran" for a k of zero, and on the search that did
        // pay that load EXPLAIN charged the time to no phase at all.
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        // Out of the resident map, files and registry intact: the next
        // request reopens it, and a reopened index has no payload index
        // until a filter asks for one.
        assert!(shards.control_handle().evict(0, "docs").await.unwrap());
        let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
        let filtered = |k: &'static str| {
            vec![
                Bytes::from_static(b"docs"),
                Bytes::from(k),
                Bytes::from_static(b"0"),
                q.clone(),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
                Bytes::from_static(b"EXPLAIN"),
            ]
        };
        let ids = |hits: &Frame| -> Vec<u64> {
            let Frame::Array(items) = hits else {
                panic!("hits are an Array, got {hits:?}");
            };
            let mut out: Vec<u64> = items
                .chunks(2)
                .map(|pair| match &pair[0] {
                    Frame::Bulk(b) => std::str::from_utf8(b).unwrap().parse().unwrap(),
                    other => panic!("an id is a Bulk string, got {other:?}"),
                })
                .collect();
            out.sort_unstable();
            out
        };

        let reply = skeg_vsearch(&filtered("0"), &shards, tenant).await;
        let (hits, text) = split_explain(&reply);
        assert!(ids(hits).is_empty(), "k 0 returns nothing: {hits:?}");
        assert!(text.contains("nothing ran"), "k 0: {text}");
        assert!(
            !text.contains("payload_index"),
            "k 0 pays no load, so it reports none: {text}"
        );
        assert_eq!(
            shards.payload_index_loaded(0, "docs").await,
            Some(false),
            "a k of zero must not build the payload index"
        );

        let reply = skeg_vsearch(&filtered("3"), &shards, tenant).await;
        let (hits, text) = split_explain(&reply);
        assert_eq!(ids(hits), vec![1, 3], "the lang=en rows: {hits:?}");
        assert!(text.contains("filter matched 2 of 3"), "{text}");
        assert_eq!(
            text.matches(" payload_index ").count(),
            2,
            "one on the shard's time line and one in the total: {text}"
        );
        assert_eq!(
            shards.payload_index_loaded(0, "docs").await,
            Some(true),
            "the filtered search paid the load"
        );

        // Paid once: the search after it finds the index already there.
        let reply = skeg_vsearch(&filtered("3"), &shards, tenant).await;
        let (hits, text) = split_explain(&reply);
        assert_eq!(ids(hits), vec![1, 3], "{hits:?}");
        assert!(
            !text.contains("payload_index"),
            "a phase that did not run is absent: {text}"
        );
    }

    #[test]
    fn explain_render_puts_the_payload_index_load_before_the_filter() {
        use crate::shard::{FilterStats, SearchBackend, SearchExplain, ShardSearchStats};
        use skeg_vector::{SearchPlan, SearchStats};
        let shard = ShardSearchStats {
            kind: 2,
            backend: SearchBackend::Disk,
            l_index: 37,
            l_used: Some(37),
            k_used: 3,
            rows: 3,
            engine: Some(SearchStats {
                plan: SearchPlan::Walk,
                l_effective: 37,
                visited: 3,
                segments: 1,
                candidates: 3,
                rerank_budget: 64,
                rerank_reads: 3,
                ..SearchStats::default()
            }),
            filter: Some(FilterStats {
                matched: 2,
                eval_ns: 400_000,
            }),
            payload_index_ns: Some(3_000_000),
            payload_ns: None,
        };
        let explained = SearchExplain {
            shards: vec![(0, shard)],
            merge_ns: 10_000,
            wall_ns: 4_000_000,
            probe: Default::default(),
        };
        let text = render_explain("docs", 0, &explained, Duration::from_millis(4));
        assert!(
            text.contains("  time payload_index 3.00ms filter "),
            "the load precedes the filter it enabled: {text}"
        );
        let total = text.split("total:\n").nth(1).expect("a total");
        assert!(total.contains(" payload_index 3.00ms filter "), "{total}");
    }

    #[tokio::test]
    async fn explain_reports_a_delta_phase_only_on_a_walk() {
        // Reported: the filtered plans have no delta phase of
        // their own (delta rows are scored inside the scan), yet the text
        // printed "delta 0.00ms" on them.
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let q = vec_arg(&[1.0, 0.0, 0.0, 2.0]);
        let (_, walk) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"0"),
                    q.clone(),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert_eq!(
            walk.matches(" delta ").count(),
            2,
            "shard and total: {walk}"
        );
        let (_, scan) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"3"),
                    Bytes::from_static(b"0"),
                    q,
                    Bytes::from_static(b"FILTER"),
                    Bytes::from_static(b"lang=en"),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(scan.contains("plan exact-scan"), "{scan}");
        assert!(!scan.contains("delta"), "a scan has no delta phase: {scan}");
    }

    #[test]
    fn explain_render_takes_l_from_the_first_shard_that_walked_and_totals_prepare() {
        // The header read L off shard 0 alone, so an
        // empty shard 0 hid the L shard 1 walked with; and `prepare` was
        // printed per shard but left out of the total.
        use crate::shard::{SearchBackend, SearchExplain, ShardSearchStats};
        use skeg_vector::{SearchPlan, SearchStats};
        let idle = ShardSearchStats {
            kind: 2,
            backend: SearchBackend::Disk,
            l_index: 37,
            l_used: None,
            k_used: 5,
            rows: 0,
            engine: None,
            payload_index_ns: None,
            filter: None,
            payload_ns: None,
        };
        let walked = ShardSearchStats {
            l_used: Some(37),
            rows: 40,
            engine: Some(SearchStats {
                plan: SearchPlan::Walk,
                l_effective: 37,
                visited: 12,
                segments: 1,
                candidates: 10,
                rerank_budget: 64,
                rerank_reads: 10,
                prepare_ns: 250_000,
                ..SearchStats::default()
            }),
            ..idle
        };
        let explained = SearchExplain {
            shards: vec![(0, idle), (1, walked)],
            merge_ns: 10_000,
            wall_ns: 1_000_000,
            probe: Default::default(),
        };
        let text = render_explain("docs", 0, &explained, Duration::from_millis(1));
        assert!(
            text.contains(" l 37 (index default) k 5 shards 2\n"),
            "{text}"
        );
        assert!(text.contains("shard 0:\n  nothing ran\n"), "{text}");
        assert!(text.contains("shard 1:\n  walk visited 12"), "{text}");
        let total = text.split("total:\n").nth(1).expect("a total");
        assert!(
            total.contains(" prepare 0.25ms"),
            "prepare reaches the total: {total}"
        );
        assert!(
            total.contains(" visited 12 candidates 10 rerank_reads 10\n"),
            "{total}"
        );
    }

    #[tokio::test]
    async fn explain_shows_the_l_when_only_a_later_shard_holds_rows() {
        // Two shards; rows placed on shard 1 only, so shard 0 answers before
        // any work and shard 1 walks.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let tenant = TenantId::ZERO;
        let created = skeg_vindex_create(
            &args(&["docs", "4", "KIND", "tq2", "BACKEND", "disk", "L", "37"]),
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        let on_shard_1: Vec<u64> = (1..200u64)
            .filter(|id| crate::shard::shard_for(&id.to_le_bytes(), 2) == 1)
            .take(3)
            .collect();
        assert_eq!(on_shard_1.len(), 3);
        for &id in &on_shard_1 {
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        }
        let reply = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                Bytes::from_static(b"EXPLAIN"),
            ],
            &shards,
            tenant,
        )
        .await;
        let (hits, text) = split_explain(&reply);
        assert!(matches!(hits, Frame::Array(h) if h.len() == 6), "{hits:?}");
        assert!(text.contains("shard 0:\n  nothing ran\n"), "{text}");
        assert!(text.contains("shard 1:\n  walk "), "{text}");
        assert!(
            text.contains(" l 37 (index default) k 3 shards 2\n"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn a_filtered_search_of_the_wrong_dimension_is_refused_before_the_payload_index_loads() {
        // Hardening after the EXPLAIN task: the dimension mismatch was caught in
        // search_vindex, after the worker had already rebuilt the payload
        // index for the filter, an O(rows) load that a request refused a
        // moment later had no business paying. The refusal now comes first.
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        assert!(shards.control_handle().evict(0, "docs").await.unwrap());
        let reply = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0]),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
            ],
            &shards,
            tenant,
        )
        .await;
        let Frame::Error(message) = reply else {
            panic!("a 3-dim query on a 4-dim index must be refused, got {reply:?}");
        };
        assert!(
            message.contains("expects 4") && message.contains("got 3"),
            "the refusal names both dimensions: {message}"
        );
        assert_eq!(
            shards.payload_index_loaded(0, "docs").await,
            Some(false),
            "the index was reopened for the existence check, and nothing more"
        );
        // The same query at the right dimension pays the load, once.
        let reply = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 2.0]),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(reply, Frame::Array(ref h) if h.len() == 4),
            "{reply:?}"
        );
        assert_eq!(shards.payload_index_loaded(0, "docs").await, Some(true));
    }

    // ── SKEG.CAPABILITIES ───────────────────────────────────────────────

    /// A capabilities map, keyed by its bulk-string keys.
    fn caps_map(frame: &Frame) -> std::collections::BTreeMap<String, Frame> {
        let Frame::Map(pairs) = frame else {
            panic!("capabilities are a RESP3 map, got {frame:?}");
        };
        pairs
            .iter()
            .map(|(k, v)| {
                let Frame::Bulk(key) = k else {
                    panic!("map keys are bulk strings, got {k:?}");
                };
                (String::from_utf8(key.to_vec()).unwrap(), v.clone())
            })
            .collect()
    }

    fn texts(frame: &Frame) -> Vec<String> {
        let Frame::Array(items) = frame else {
            panic!("expected an array, got {frame:?}");
        };
        items.iter().map(text).collect()
    }

    async fn capabilities_of(shards: &ShardSet, backend: Option<&Arc<dyn TenantBackend>>) -> Frame {
        capabilities_as(shards, backend, TenantId::ZERO).await
    }

    async fn capabilities_as(
        shards: &ShardSet,
        backend: Option<&Arc<dyn TenantBackend>>,
        mut tenant: TenantId,
    ) -> Frame {
        let mut state = ConnectionState::new(0);
        let mut authed = false;
        dispatch_command(
            Command::SkegCapabilities,
            &mut state,
            &mut tenant,
            &mut authed,
            shards,
            backend,
            Peer::UNKNOWN,
            None,
        )
        .await
    }

    #[tokio::test]
    async fn capabilities_say_what_this_server_accepts_and_the_limits_it_enforces() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let caps = caps_map(&capabilities_of(&shards, None).await);
        let keys: Vec<&String> = caps.keys().collect();
        assert_eq!(
            keys,
            [
                "access_mode",
                "auth",
                "backends",
                "codes_placement",
                "create_default_kind",
                "features",
                "graph_placement",
                "kind_constraints",
                "kinds",
                "limits",
                "memory_profile",
                "persistence",
                "resp_versions",
                "server",
                "version",
                "wire",
            ]
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .iter()
            .collect::<Vec<_>>(),
            "exactly the contract's keys: {caps:?}"
        );
        // The target placement of a server opened with no profile and no flag.
        assert_eq!(text(&caps["memory_profile"]), "latency");
        assert_eq!(text(&caps["graph_placement"]), "heap");
        assert_eq!(text(&caps["codes_placement"]), "heap");
        assert_eq!(text(&caps["server"]), "skeg");
        assert_eq!(text(&caps["version"]), env!("CARGO_PKG_VERSION"));
        assert_eq!(text(&caps["wire"]), "resp");
        let Frame::Array(versions) = &caps["resp_versions"] else {
            panic!()
        };
        assert_eq!(versions.iter().map(int).collect::<Vec<_>>(), vec![2, 3]);

        // Every kind, in wire order, and every backend, is one VINDEX.CREATE
        // accepts; the default kind is the one CREATE uses without a KIND.
        let kinds = texts(&caps["kinds"]);
        assert_eq!(kinds, ["f32", "int8", "binary", "tq1", "tq2", "tq4"]);
        // Two orthogonal properties, listed separately: which pairings
        // CREATE accepts is stated by its own refusals, not enumerated here.
        let backends = texts(&caps["backends"]);
        assert_eq!(backends, ["flat", "disk"]);
        let persistence = texts(&caps["persistence"]);
        assert_eq!(persistence, ["ephemeral", "durable"]);
        // `kind_constraints` is the engine's own rule, from the function
        // `validate_dim` uses: `multiple` and `2 * multiple` create, `multiple
        // + 1` is refused where the multiple is above one, and the
        // unconstrained kinds accept a dimension of 3.
        // the test hid tq1/tq2/tq4's rules behind a blanket dimension of 8,
        // and the map did not state them).
        let constraints = caps_map(&caps["kind_constraints"]);
        let mut sorted_kinds = kinds.clone();
        sorted_kinds.sort();
        assert_eq!(
            constraints.keys().cloned().collect::<Vec<_>>(),
            sorted_kinds,
            "one rule per kind"
        );
        for kind in &kinds {
            let rule = caps_map(&constraints[kind]);
            assert_eq!(rule.keys().collect::<Vec<_>>(), ["dim_multiple"], "{kind}");
            let multiple = int(&rule["dim_multiple"]);
            let expected = match kind.as_str() {
                "tq1" => 8,
                "tq2" => 4,
                "tq4" => 2,
                _ => 1,
            };
            assert_eq!(multiple, expected, "{kind}");
            // The disk backend builds int8 and TurboQuant; f32 and binary are
            // the flat backend's: each kind's rule is tried where it is made.
            let on_disk = !matches!(kind.as_str(), "f32" | "binary");
            let home = if on_disk { "disk" } else { "flat" };
            let creates = |dim: i64| {
                let shards = &shards;
                async move {
                    let name = format!("k-{kind}-{dim}");
                    let dim = dim.to_string();
                    let persistence = if on_disk { "durable" } else { "ephemeral" };
                    let created = skeg_vindex_create(
                        &args(&[
                            &name,
                            &dim,
                            "KIND",
                            kind,
                            "BACKEND",
                            home,
                            "PERSISTENCE",
                            persistence,
                        ]),
                        shards,
                        tenant,
                    )
                    .await;
                    matches!(created, Frame::Simple(ref s) if s == "OK")
                }
            };
            assert!(creates(multiple).await, "{kind}: the multiple creates");
            assert!(
                creates(2 * multiple).await,
                "{kind}: twice the multiple creates"
            );
            if multiple > 1 {
                let odd = (multiple + 1).to_string();
                let persistence = if on_disk { "durable" } else { "ephemeral" };
                let refused = skeg_vindex_create(
                    &args(&[
                        "odd",
                        &odd,
                        "KIND",
                        kind,
                        "BACKEND",
                        home,
                        "PERSISTENCE",
                        persistence,
                    ]),
                    &shards,
                    tenant,
                )
                .await;
                assert!(
                    matches!(refused, Frame::Error(ref e) if e.contains("divisible")),
                    "{kind}: a dimension off the multiple is refused: {refused:?}"
                );
            } else {
                assert!(creates(3).await, "{kind}: any positive dimension");
            }
            // Every advertised backend must be creatable in the pairing
            // the create accepts for it - `backends` and `persistence` are
            // orthogonal lists, not a cross product, so the pairing is
            // named here rather than assumed.
            for backend in &backends {
                let name = format!("k-{kind}-{backend}");
                let dim = multiple.to_string();
                let persistence = if backend == "flat" {
                    "ephemeral"
                } else {
                    "durable"
                };
                let created = skeg_vindex_create(
                    &args(&[
                        &name,
                        &dim,
                        "KIND",
                        kind,
                        "BACKEND",
                        backend,
                        "PERSISTENCE",
                        persistence,
                    ]),
                    &shards,
                    tenant,
                )
                .await;
                if backend == "disk" && !on_disk {
                    assert!(
                        matches!(created, Frame::Error(ref e) if e.contains("not supported by the disk backend")),
                        "{kind} {backend}: {created:?}"
                    );
                    continue;
                }
                assert!(
                    matches!(created, Frame::Simple(ref s) if s == "OK"),
                    "{kind} {backend} {persistence}: {created:?}"
                );
            }
        }
        let created = skeg_vindex_create(&args(&["nokind", "4", "disk"]), &shards, tenant).await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        let info = info_map(&skeg_vindex_info(b"nokind", &shards, tenant).await);
        assert_eq!(text(&caps["create_default_kind"]), text(&info["kind"]));
        assert_eq!(text(&caps["create_default_kind"]), "tq2");

        // A read-write server with no tenant backend: mutations accepted,
        // authentication neither supported nor required.
        assert_eq!(text(&caps["access_mode"]), "read-write");
        let auth = caps_map(&caps["auth"]);
        assert_eq!(auth.keys().collect::<Vec<_>>(), ["required", "supported"]);
        assert_eq!(auth["supported"], Frame::Boolean(false), "{auth:?}");
        assert_eq!(auth["required"], Frame::Boolean(false), "{auth:?}");

        // Every feature named is a call that succeeds. The list is the
        // build's surface: it does not depend on the configuration, so
        // authentication is not in it (`auth` says that).
        let features = texts(&caps["features"]);
        for f in [
            "vindex.info",
            "vindex.create.keywords",
            "vindex.create.l",
            "vindex.create.ifnotexists",
            "vindex.alter",
            "vsearch.withpayload",
            "vsearch.filter",
            "vsearch.explain",
            "vget.withpayload",
        ] {
            assert!(
                features.iter().any(|x| x == f),
                "{f} missing from {features:?}"
            );
        }
        assert!(
            !features.iter().any(|x| x.starts_with("tenant.")),
            "the surface does not depend on the configuration: {features:?}"
        );
        let created = skeg_vindex_create(
            &args(&[
                "feat",
                "4",
                "KIND",
                "tq2",
                "BACKEND",
                "disk",
                "L",
                "37",
                "IFNOTEXISTS",
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        let set = skeg_vset(
            &[
                Bytes::from_static(b"feat"),
                Bytes::from_static(b"1"),
                vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                Bytes::from_static(b"PAYLOAD"),
                Bytes::from_static(b"lang=en"),
            ],
            &shards,
            tenant,
            None,
        )
        .await;
        assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        let searched = skeg_vsearch(
            &[
                Bytes::from_static(b"feat"),
                Bytes::from_static(b"1"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                Bytes::from_static(b"WITHPAYLOAD"),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
                Bytes::from_static(b"EXPLAIN"),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(searched, Frame::Array(ref a) if a.len() == 2),
            "{searched:?}"
        );

        // The limits are the ones the server enforces: L past max_l is
        // refused at CREATE and clamped at VSEARCH, k past max_k is clamped.
        let limits = caps_map(&caps["limits"]);
        assert_eq!(
            limits.keys().collect::<Vec<_>>(),
            [
                "index_name_max_bytes",
                "max_dim",
                "max_k",
                "max_l",
                "payload_max_bytes",
                "vmset_max_items",
                "vmset_max_vector_bytes",
            ]
        );
        let max_dim = int(&limits["max_dim"]);
        let max_k = int(&limits["max_k"]);
        let max_l = int(&limits["max_l"]);
        assert_eq!(max_dim, 65_536);
        assert_eq!(max_k, 4096);
        assert_eq!(max_l, 8192);
        let over_dim = (max_dim + 1).to_string();
        let refused = skeg_vindex_create(
            &args(&["too-wide", &over_dim, "int8", "disk"]),
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(refused, Frame::Error(ref e) if e.contains("65536")),
            "{refused:?}"
        );
        let over_l = (max_l + 1).to_string();
        let refused = skeg_vindex_create(
            &args(&[
                "too-deep", "4", "KIND", "tq2", "BACKEND", "disk", "L", &over_l,
            ]),
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(refused, Frame::Error(ref e) if e.contains("at most")),
            "{refused:?}"
        );
        let (_, explained) = split_explain(
            &skeg_vsearch(
                &[
                    Bytes::from_static(b"feat"),
                    Bytes::from((max_k + 1).to_string()),
                    Bytes::from(over_l),
                    vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                    Bytes::from_static(b"EXPLAIN"),
                ],
                &shards,
                tenant,
            )
            .await,
        );
        assert!(
            explained.contains(&format!(" l {max_l} (clamped)")),
            "{explained}"
        );
        assert!(explained.contains(&format!(" k {max_k} ")), "{explained}");
    }

    /// The contract's table: each typed refusal's line is `ERR [CODE] ...`,
    /// one code per decision, and the reason follows unchanged.
    #[test]
    fn every_typed_shard_refusal_carries_its_code() {
        use crate::shard::ShardError as E;
        let ix = || "docs".to_owned();
        let table: Vec<(E, &str)> = vec![
            (E::NotFound { index: ix() }, "NOT_FOUND"),
            (E::AlreadyExists(ix()), "EXISTS"),
            (
                E::DimMismatch {
                    index: ix(),
                    expected: 4,
                    got: 3,
                },
                "DIM_MISMATCH",
            ),
            (E::InvalidRequest("bad".into()), "INVALID"),
            (E::IndexUnreadable { index: ix() }, "INDEX_FAULT"),
            (E::IndexStateUnknown { index: ix() }, "INDEX_FAULT"),
            (
                E::IndexIncomplete {
                    index: ix(),
                    held: 1,
                    of: 2,
                },
                "INDEX_FAULT",
            ),
            (E::ShardsDisagree { index: ix() }, "INDEX_FAULT"),
            (E::IndexInconsistent { index: ix() }, "INDEX_FAULT"),
            (
                E::IndexPredatesGenerations {
                    index: ix(),
                    convertible: false,
                },
                "INDEX_FAULT",
            ),
            (
                E::IndexNeedsConversion {
                    index: ix(),
                    form: crate::shard::LegacyForm::Of07,
                },
                "NEEDS_CONVERSION",
            ),
            (E::Storage("disk".into()), "STORAGE"),
            (E::Unavailable, "STORAGE"),
            (E::Busy, "BUSY"),
        ];
        for (e, code) in table {
            let Frame::Error(line) = shard_error(&e, TenantId::ZERO) else {
                panic!("{e:?}: an error line");
            };
            let word = if code == "BUSY" {
                "BACKPRESSURE"
            } else {
                "ERR"
            };
            assert!(
                line.starts_with(&format!("{word} [{code}] ")),
                "{e:?}: {line}"
            );
        }
        // CROSSSLOT names itself and a backend's line passes as written.
        let cross = crate::admission::AdmissionError::CrossSlot.wire_message();
        assert!(
            cross.starts_with("CROSSSLOT ") && !cross.contains('['),
            "{cross}"
        );
        let backend = crate::admission::AdmissionError::Backend {
            message: "RATELIMITED tenant request rate exceeded".into(),
        };
        assert_eq!(
            backend.wire_message(),
            "RATELIMITED tenant request rate exceeded"
        );
    }

    /// A command the parser refuses is `ERR [SYNTAX] ...`.
    #[test]
    fn a_parse_refusal_is_syntax() {
        let reply =
            Refusal::Parse(skeg_resp3::CommandError::WrongArity { command: "GET" }).into_frame();
        assert!(
            matches!(reply, Frame::Error(ref e) if e == "ERR [SYNTAX] wrong number of arguments for 'GET'"),
            "{reply:?}"
        );
    }

    /// The announced write limits are the enforced constants, and each holds
    /// at its value and refuses one past it.
    #[tokio::test]
    async fn the_announced_write_limits_hold_at_the_boundary() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let caps = caps_map(&capabilities_of(&shards, None).await);
        let limits = caps_map(&caps["limits"]);
        let at = |k: &str| usize::try_from(int(&limits[k])).unwrap();
        assert_eq!(at("vmset_max_items"), MAX_VMSET_ITEMS);
        assert_eq!(at("vmset_max_vector_bytes"), MAX_VMSET_BYTES);
        assert_eq!(at("payload_max_bytes"), MAX_PAYLOAD_BYTES);
        assert_eq!(at("index_name_max_bytes"), crate::shard::MAX_VINDEX_NAME);

        let name = "n".repeat(at("index_name_max_bytes"));
        let made = skeg_vindex_create(&args(&[&name, "4", "int8", "disk"]), &shards, tenant).await;
        assert!(
            matches!(made, Frame::Simple(ref s) if s == "OK"),
            "{made:?}"
        );
        let past = format!("{name}n");
        let refused =
            skeg_vindex_create(&args(&[&past, "4", "int8", "disk"]), &shards, tenant).await;
        assert!(matches!(refused, Frame::Error(_)), "{refused:?}");

        let v = vec_arg(&[1.0, 0.0, 0.0, 0.0]);
        let vset = |payload: usize| {
            let a = vec![
                Bytes::from(name.clone()),
                Bytes::from_static(b"1"),
                v.clone(),
                Bytes::from_static(b"PAYLOAD"),
                Bytes::from(vec![b'p'; payload]),
            ];
            let shards = &shards;
            async move { skeg_vset(&a, shards, tenant, None).await }
        };
        let ok = vset(at("payload_max_bytes")).await;
        assert!(matches!(ok, Frame::Simple(ref s) if s == "OK"), "{ok:?}");
        let over = vset(at("payload_max_bytes") + 1).await;
        assert!(
            matches!(over, Frame::Error(ref e) if e.contains("payload bytes")),
            "{over:?}"
        );

        // Exactly the item cap is one array of answers, one per item.
        let mut items = vec![Bytes::from(name.clone())];
        for id in 0..at("vmset_max_items") {
            items.extend([Bytes::from(id.to_string()), v.clone(), Bytes::new()]);
        }
        let Frame::Array(answers) = skeg_vmset(&items, &shards, tenant, None).await else {
            panic!("exactly the item cap is admitted");
        };
        assert_eq!(answers.len(), at("vmset_max_items"));

        // Exactly the vector-byte cap passes that gate: each item is then
        // refused on its own (its dimension), in an array, not the frame.
        let half = Bytes::from(vec![0u8; at("vmset_max_vector_bytes") / 2]);
        let two = |extra: usize| {
            let mut last = half.to_vec();
            last.extend(std::iter::repeat_n(0u8, extra));
            vec![
                Bytes::from(name.clone()),
                Bytes::from_static(b"1"),
                half.clone(),
                Bytes::new(),
                Bytes::from_static(b"2"),
                Bytes::from(last),
                Bytes::new(),
            ]
        };
        let exact = skeg_vmset(&two(0), &shards, tenant, None).await;
        assert!(
            matches!(exact, Frame::Array(ref a) if a.len() == 2),
            "{exact:?}"
        );
        let over = skeg_vmset(&two(4), &shards, tenant, None).await;
        assert!(
            matches!(over, Frame::Error(ref e) if e.contains("vector bytes")),
            "{over:?}"
        );
    }

    /// `NOPAYLOAD` items write their rows and keep a payload already there, as
    /// an empty field does, and the batch meets the same limits.
    #[tokio::test]
    async fn a_nopayload_vmset_writes_rows_like_one_with_empty_fields() {
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let t = TenantId::ZERO;
        skeg_vindex_create(&args(&["docs", "4", "int8", "disk"]), &shards, t).await;
        let (old, new) = ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]);
        let word = |w: &str| Bytes::copy_from_slice(w.as_bytes());
        let first = [word("docs"), word("1"), vec_arg(&old), word("k=v")];
        skeg_vmset(&first, &shards, t, None).await;

        let bare = |items: Vec<Bytes>| [vec![word("docs"), word("NOPAYLOAD")], items].concat();
        let batch = bare(vec![word("1"), vec_arg(&new), word("2"), vec_arg(&new)]);
        let Frame::Array(answers) = skeg_vmset(&batch, &shards, t, None).await else {
            panic!("one answer per item");
        };
        assert_eq!(answers.len(), 2);
        assert!(
            answers
                .iter()
                .all(|a| matches!(a, Frame::Simple(s) if s == "OK")),
            "{answers:?}"
        );
        assert!(vmset_reply_upper_bound(&batch) >= 2 * MAX_VMSET_ERROR_LEN);
        for id in [1, 2] {
            assert_eq!(shards.vget("docs", id).await.unwrap().unwrap(), new);
        }
        let found = shards
            .vsearch("docs", new.to_vec(), 2, 0, 0, true, None)
            .await
            .unwrap();
        let payload = |id| found.hits.iter().find(|h| h.0 == id).unwrap().2.clone();
        assert_eq!(payload(1), Some(word("k=v")));
        assert_eq!(payload(2), None);

        // Three bytes are no vector: naming the limit instead proves the
        // batch was refused before its items were read.
        let many = (0..=MAX_VMSET_ITEMS).flat_map(|id| [word(&id.to_string()), word("abc")]);
        let half = Bytes::from(vec![0u8; MAX_VMSET_BYTES / 2 + 8]);
        let wide = vec![word("1"), half.clone(), word("2"), half];
        for (batch, limit) in [(many.collect(), "items"), (wide, "vector bytes")] {
            let Frame::Error(e) = skeg_vmset(&bare(batch), &shards, t, None).await else {
                panic!("a batch over the limit on {limit} is refused");
            };
            assert!(e.contains(&format!("SKEG.VMSET {limit}")), "{e}");
        }
    }

    /// One error for a whole `SKEG.VMSET` applies none of its items, and the
    /// store reopened says the same; a mixed batch answers per item and keeps
    /// the items that succeeded.
    #[tokio::test]
    async fn a_vmset_refused_whole_changes_no_row_across_a_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let t = TenantId::ZERO;
        let old = vec_arg(&[1.0, 0.0, 0.0, 0.0]);
        let new = vec_arg(&[0.0, 1.0, 0.0, 0.0]);
        let item = |id: &'static str, v: &Bytes, payload: Bytes| {
            [Bytes::from_static(id.as_bytes()), v.clone(), payload]
        };
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            let made = skeg_vindex_create(&args(&["docs", "4", "int8", "disk"]), &shards, t).await;
            assert!(
                matches!(made, Frame::Simple(ref s) if s == "OK"),
                "{made:?}"
            );
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"1"),
                    old.clone(),
                ],
                &shards,
                t,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");

            // Each batch overwrites row 1 and adds row 2, and is refused whole.
            let name = Bytes::from_static(b"docs");
            let too_big = Bytes::from(vec![b'p'; MAX_PAYLOAD_BYTES + 1]);
            let wide = Bytes::from(vec![0u8; MAX_VMSET_BYTES]);
            let refused: Vec<(&str, Vec<Bytes>)> = vec![
                (
                    "arity",
                    [name.clone()]
                        .into_iter()
                        .chain(item("1", &new, Bytes::new()))
                        .chain([Bytes::from_static(b"2")])
                        .collect(),
                ),
                (
                    "payload",
                    [name.clone()]
                        .into_iter()
                        .chain(item("1", &new, Bytes::new()))
                        .chain(item("2", &new, too_big))
                        .collect(),
                ),
                (
                    "vector bytes",
                    [name.clone()]
                        .into_iter()
                        .chain(item("1", &new, Bytes::new()))
                        .chain(item("2", &wide, Bytes::new()))
                        .collect(),
                ),
            ];
            for (what, batch) in refused {
                let reply = skeg_vmset(&batch, &shards, t, None).await;
                assert!(
                    matches!(reply, Frame::Error(_)),
                    "{what}: one error for the whole batch, got {reply:?}"
                );
            }

            // A mixed batch: row 3 is written, the short vector is refused alone.
            let mixed: Vec<Bytes> = [name.clone()]
                .into_iter()
                .chain(item("3", &new, Bytes::from_static(b"k=v")))
                .chain(item("4", &vec_arg(&[1.0, 0.0]), Bytes::new()))
                .collect();
            let Frame::Array(answers) = skeg_vmset(&mixed, &shards, t, None).await else {
                panic!("a mixed batch answers per item");
            };
            assert!(
                matches!(answers[0], Frame::Simple(ref s) if s == "OK"),
                "{answers:?}"
            );
            assert!(
                matches!(answers[1], Frame::Error(ref e) if e.starts_with("ERR [DIM_MISMATCH] ")),
                "{answers:?}"
            );
            shards.shutdown().await.unwrap();
        }
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let get = |id: &'static str| {
            let a = [
                Bytes::from_static(b"docs"),
                Bytes::from_static(id.as_bytes()),
            ];
            let shards = &shards;
            async move { skeg_vget(&a, shards, t).await }
        };
        assert!(
            matches!(get("1").await, Frame::Bulk(ref b) if *b == old),
            "row 1 keeps its vector"
        );
        assert!(
            matches!(get("2").await, Frame::Null),
            "row 2 was never written"
        );
        assert!(
            matches!(get("3").await, Frame::Bulk(ref b) if *b == new),
            "the item that succeeded stays"
        );
        assert!(
            matches!(get("4").await, Frame::Null),
            "the refused item is absent"
        );
        shards.shutdown().await.unwrap();
    }

    /// A tenant's scope takes from the name limit, and the map says so for
    /// the connection that asks.
    #[tokio::test]
    async fn the_name_limit_announced_to_a_tenant_is_its_own() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::from_bytes([7; 16]);
        let caps = caps_map(&capabilities_as(&shards, None, tenant).await);
        let most =
            usize::try_from(int(&caps_map(&caps["limits"])["index_name_max_bytes"])).unwrap();
        assert_eq!(
            most,
            crate::shard::MAX_VINDEX_NAME - scoped_vindex_name(tenant, "").len()
        );
        let name = "t".repeat(most);
        let made = skeg_vindex_create(&args(&[&name, "4", "int8", "disk"]), &shards, tenant).await;
        assert!(
            matches!(made, Frame::Simple(ref s) if s == "OK"),
            "{made:?}"
        );
        let past = format!("{name}t");
        let refused =
            skeg_vindex_create(&args(&[&past, "4", "int8", "disk"]), &shards, tenant).await;
        assert!(
            matches!(refused, Frame::Error(ref e) if e.contains(&format!("at most {most} bytes"))),
            "{refused:?}"
        );
    }

    #[tokio::test]
    async fn hello_3_carries_the_same_capabilities_frame_and_resp2_does_not() {
        let (_dir, shards) = fresh_shards().await;
        let caps = capabilities_of(&shards, None).await;
        let mut state = ConnectionState::new(0);
        let mut tenant = TenantId::ZERO;

        let mut authed = false;
        let hello = |protover: Option<u8>| {
            Command::Hello(skeg_resp3::HelloArgs {
                protover,
                auth: None,
                setname: None,
            })
        };
        let v3 = dispatch_command(
            hello(Some(3)),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            None,
            Peer::UNKNOWN,
            None,
        )
        .await;
        let m = caps_map(&v3);
        assert_eq!(int(&m["proto"]), 3);
        assert_eq!(
            m.get("skeg"),
            Some(&caps),
            "one construction, two surfaces: {v3:?}"
        );
        let again = dispatch_command(
            hello(None),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            None,
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert_eq!(
            caps_map(&again).get("skeg"),
            Some(&caps),
            "HELLO after HELLO 3 stays RESP3"
        );
        let v2 = dispatch_command(
            hello(Some(2)),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            None,
            Peer::UNKNOWN,
            None,
        )
        .await;
        let m = caps_map(&v2);
        assert_eq!(int(&m["proto"]), 2);
        assert!(
            !m.contains_key("skeg"),
            "RESP2 carries no extension: {v2:?}"
        );
        assert_eq!(m.len(), 7);
    }

    /// HELLO 3's `skeg` value on a connection that reached RESP3, for a
    /// frame-by-frame comparison with SKEG.CAPABILITIES.
    async fn hello_skeg(
        shards: &ShardSet,
        backend: Option<&Arc<dyn TenantBackend>>,
        auth: Option<(&str, &str)>,
    ) -> Frame {
        hello_skeg_as(shards, backend, auth).await.0
    }

    /// `hello_skeg`, with the tenant the connection ended up as.
    async fn hello_skeg_as(
        shards: &ShardSet,
        backend: Option<&Arc<dyn TenantBackend>>,
        auth: Option<(&str, &str)>,
    ) -> (Frame, TenantId) {
        let mut state = ConnectionState::new(0);
        let mut tenant = TenantId::ZERO;
        let mut authed = false;
        let reply = dispatch_command(
            Command::Hello(skeg_resp3::HelloArgs {
                protover: Some(3),
                auth: auth.map(|(u, p)| (u.to_owned(), p.to_owned())),
                setname: None,
            }),
            &mut state,
            &mut tenant,
            &mut authed,
            shards,
            backend,
            Peer::UNKNOWN,
            None,
        )
        .await;
        let skeg = caps_map(&reply)
            .remove("skeg")
            .unwrap_or_else(|| panic!("HELLO 3 carries skeg: {reply:?}"));
        (skeg, tenant)
    }

    #[tokio::test]
    async fn capabilities_report_the_access_mode_and_the_auth_policy_of_this_process() {
        // The map could not tell a serve (read-only)
        // process from a read-write one, nor a lenient tenant backend from
        // a strict one. `features` stays the build's surface; `access_mode`
        // and `auth` say what this process does with it. The same frame
        // comes out of HELLO 3, in every policy and both modes; on strict,
        // only after AUTH (the gate refuses everything else, on the
        // process test).
        let dir = TempDir::new().unwrap();
        let rw = ShardSet::open(dir.path(), 1).unwrap();
        let strict: Arc<dyn TenantBackend> = Arc::new(StrictBackend);
        let lenient: Arc<dyn TenantBackend> = Arc::new(RbacBackend {
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let expect_auth = |caps: &Frame, supported: bool, required: bool| {
            let m = caps_map(caps);
            let auth = caps_map(&m["auth"]);
            assert_eq!(auth["supported"], Frame::Boolean(supported), "{m:?}");
            assert_eq!(auth["required"], Frame::Boolean(required), "{m:?}");
            assert!(
                !texts(&m["features"])
                    .iter()
                    .any(|f| f.starts_with("tenant.")),
                "features are the build's surface, not the configuration: {m:?}"
            );
        };
        let none = capabilities_of(&rw, None).await;
        expect_auth(&none, false, false);
        assert_eq!(hello_skeg(&rw, None, None).await, none);
        let on_lenient = capabilities_of(&rw, Some(&lenient)).await;
        expect_auth(&on_lenient, true, false);
        assert_eq!(hello_skeg(&rw, Some(&lenient), None).await, on_lenient);
        let on_strict = capabilities_of(&rw, Some(&strict)).await;
        expect_auth(&on_strict, true, true);
        // After AUTH the connection is a tenant's, and so is the name limit
        // its map carries: the same frame CAPABILITIES gives that tenant.
        let (hello, tenant) = hello_skeg_as(&rw, Some(&strict), Some(("u", "pw"))).await;
        assert_ne!(tenant, TenantId::ZERO);
        assert_eq!(hello, capabilities_as(&rw, Some(&strict), tenant).await);
        assert_eq!(text(&caps_map(&on_strict)["access_mode"]), "read-write");
        drop(rw);

        let ro = ShardSet::open_mode(dir.path(), 1, true, QuantKind::Int8).unwrap();
        let serve = capabilities_of(&ro, None).await;
        assert_eq!(text(&caps_map(&serve)["access_mode"]), "read-only");
        assert_eq!(hello_skeg(&ro, None, None).await, serve);
        let serve_strict = capabilities_of(&ro, Some(&strict)).await;
        assert_eq!(text(&caps_map(&serve_strict)["access_mode"]), "read-only");
        expect_auth(&serve_strict, true, true);
        // The surface is still the surface: a client learns the command
        // exists and, from access_mode, that this process refuses it.
        assert!(
            texts(&caps_map(&serve)["features"])
                .iter()
                .any(|f| f == "vindex.create.keywords")
        );
        let refused = skeg_vindex_create(&args(&["nope", "4", "disk"]), &ro, TenantId::ZERO).await;
        assert!(
            matches!(refused, Frame::Error(ref e) if e.contains("read-only")),
            "{refused:?}"
        );
    }

    // ── The pre-authentication barrier ─────────────────────────────────

    /// A strict backend with one user, `u` / `pw`.
    struct StrictBackend;

    impl TenantBackend for StrictBackend {
        fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
            (user == "u" && password == b"pw").then(|| tid_from_name("acme"))
        }
        fn has_tenant(&self, _id: TenantId) -> bool {
            true
        }
        fn anonymous_policy(&self) -> AnonymousPolicy {
            AnonymousPolicy::Strict
        }
        fn admit(&self, _a: Admission) -> Result<crate::AdmitGuard, crate::AdmitRejected> {
            Ok(crate::AdmitGuard::allow())
        }
    }

    #[test]
    fn the_gate_lets_only_hello_through_a_strict_server_before_authentication() {
        let strict: Arc<dyn TenantBackend> = Arc::new(StrictBackend);
        let lenient: Arc<dyn TenantBackend> = Arc::new(RbacBackend {
            seen: std::sync::Mutex::new(Vec::new()),
        });
        let hello = || {
            Command::Hello(skeg_resp3::HelloArgs {
                protover: Some(3),
                auth: None,
                setname: None,
            })
        };
        let gated: Vec<Command> = vec![
            Command::SkegCapabilities,
            Command::Get {
                key: Bytes::from_static(b"x"),
            },
            Command::Ping(None),
            Command::SkegVindexList,
            Command::SkegStats,
        ];
        for cmd in &gated {
            let refused = gate_before_auth(Ok(cmd.clone()), false, Some(&*strict));
            assert!(
                matches!(refused, Err(Refusal::NoAuth)),
                "{cmd:?} must be refused before authentication on a strict server"
            );
            assert!(
                gate_before_auth(Ok(cmd.clone()), true, Some(&*strict)).is_ok(),
                "{cmd:?} passes once authenticated"
            );
            assert!(
                gate_before_auth(Ok(cmd.clone()), false, Some(&*lenient)).is_ok(),
                "{cmd:?} passes on a lenient server"
            );
            assert!(
                gate_before_auth(Ok(cmd.clone()), false, None).is_ok(),
                "{cmd:?} passes with no tenant backend"
            );
        }
        // A bare HELLO learns nothing either; only a HELLO carrying AUTH
        // passes, and a command the parser refuses gets the same NOAUTH, not
        // the parse error that would name the surface (the decoder's own
        // errors are gated in the connection loop, tested on the process).
        assert!(matches!(
            gate_before_auth(Ok(hello()), false, Some(&*strict)),
            Err(Refusal::NoAuth)
        ));
        let with_auth = Command::Hello(skeg_resp3::HelloArgs {
            protover: Some(3),
            auth: Some(("u".to_owned(), "pw".to_owned())),
            setname: None,
        });
        assert!(gate_before_auth(Ok(with_auth), false, Some(&*strict)).is_ok());
        let bad = || {
            Err(skeg_resp3::CommandError::WrongArity {
                command: "SKEG.STATS",
            })
        };
        assert!(matches!(
            gate_before_auth(bad(), false, Some(&*strict)),
            Err(Refusal::NoAuth)
        ));
        assert!(matches!(
            gate_before_auth(bad(), true, Some(&*strict)),
            Err(Refusal::Parse(_))
        ));
        assert!(matches!(
            gate_before_auth(bad(), false, Some(&*lenient)),
            Err(Refusal::Parse(_))
        ));
        assert!(gate_before_auth(Ok(hello()), true, Some(&*strict)).is_ok());
        assert_eq!(
            Refusal::NoAuth.into_frame(),
            Frame::Error(NOAUTH_STRICT.into())
        );
    }

    #[tokio::test]
    async fn only_a_verified_hello_auth_authenticates_the_connection() {
        let (_dir, shards) = fresh_shards().await;
        let backend: Arc<dyn TenantBackend> = Arc::new(StrictBackend);
        let mut state = ConnectionState::new(0);
        let mut tenant = TenantId::ZERO;
        let mut authed = false;
        let hello = |user: &str, pass: &str| {
            Command::Hello(skeg_resp3::HelloArgs {
                protover: Some(3),
                auth: Some((user.to_owned(), pass.to_owned())),
                setname: None,
            })
        };
        let wrong = dispatch_command(
            hello("u", "nope"),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(wrong, Frame::Error(ref e) if e.starts_with("WRONGPASS")),
            "{wrong:?}"
        );
        assert!(!authed, "a failed AUTH changes no state");
        assert_eq!(tenant, TenantId::ZERO);
        let anonymous = dispatch_command(
            Command::Hello(skeg_resp3::HelloArgs {
                protover: Some(3),
                auth: None,
                setname: None,
            }),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(anonymous, Frame::Error(ref e) if e.starts_with("NOAUTH")),
            "{anonymous:?}"
        );
        assert!(!authed);
        let right = dispatch_command(
            hello("u", "pw"),
            &mut state,
            &mut tenant,
            &mut authed,
            &shards,
            Some(&backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(matches!(right, Frame::Map(_)), "{right:?}");
        assert!(authed, "a verified AUTH authenticates");
        assert_eq!(tenant, tid_from_name("acme"));
    }

    // ── Error semantics: expected value, received value, and the fix ────

    #[tokio::test]
    async fn non_finite_vectors_are_invalid_requests_on_the_wire() {
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let bad = vec_arg(&[1.0, f32::NAN, 0.0, 0.0]);

        let set = skeg_vset(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"9"),
                bad.clone(),
            ],
            &shards,
            tenant,
            None,
        )
        .await;
        assert!(
            matches!(set, Frame::Error(ref e) if e.contains("component 1 must be finite")),
            "VSET: {set:?}"
        );

        let searched = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                bad,
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(searched, Frame::Error(ref e) if e.contains("component 1 must be finite")),
            "VSEARCH: {searched:?}"
        );
    }

    #[tokio::test]
    async fn a_wrong_dimension_names_the_index_the_expected_and_the_received_and_the_fix() {
        // The two errors every developer meets on day one. The rule for
        // every error this release touches: name the expected value, the
        // received value and the command that resolves it.
        let (_dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        let set = skeg_vset(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"9"),
                vec_arg(&[1.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
            None,
        )
        .await;
        let Frame::Error(message) = set else {
            panic!("a 3-dim VSET on a 4-dim index must be refused, got {set:?}");
        };
        assert_eq!(
            message,
            "ERR [DIM_MISMATCH] vector dim mismatch: index 'docs' expects 4, got 3 (SKEG.VINDEX.INFO docs)"
        );
        let searched = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
        )
        .await;
        let Frame::Error(message) = searched else {
            panic!("a 3-dim VSEARCH on a 4-dim index must be refused, got {searched:?}");
        };
        assert_eq!(
            message,
            "ERR [DIM_MISMATCH] vector dim mismatch: index 'docs' expects 4, got 3 (SKEG.VINDEX.INFO docs)"
        );
        // The same, filtered: the check that runs before the payload index
        // loads says the same words.
        let filtered = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0]),
                Bytes::from_static(b"FILTER"),
                Bytes::from_static(b"lang=en"),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(filtered, Frame::Error(ref e) if e == "ERR [DIM_MISMATCH] vector dim mismatch: index 'docs' expects 4, got 3 (SKEG.VINDEX.INFO docs)"),
            "{filtered:?}"
        );
    }

    #[tokio::test]
    async fn a_missing_index_names_the_command_that_lists_them() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let want = "ERR [NOT_FOUND] vindex 'nope' not found; SKEG.VINDEX.LIST lists the indexes you can see";
        let set = skeg_vset(
            &[
                Bytes::from_static(b"nope"),
                Bytes::from_static(b"1"),
                vec_arg(&[1.0, 0.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
            None,
        )
        .await;
        assert!(
            matches!(set, Frame::Error(ref e) if e == want),
            "VSET: {set:?}"
        );
        let searched = skeg_vsearch(
            &[
                Bytes::from_static(b"nope"),
                Bytes::from_static(b"3"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(searched, Frame::Error(ref e) if e == want),
            "VSEARCH: {searched:?}"
        );
        let got = skeg_vget(&args(&["nope", "1"]), &shards, tenant).await;
        assert!(
            matches!(got, Frame::Error(ref e) if e == want),
            "VGET: {got:?}"
        );
        let info = skeg_vindex_info(b"nope", &shards, tenant).await;
        assert!(
            matches!(info, Frame::Error(ref e) if e == want),
            "INFO: {info:?}"
        );
    }

    /// WITHPAYLOAD: four fields, payload states, absent row; plain VGET unchanged.
    #[tokio::test]
    async fn vget_withpayload_answers_the_row_in_four_fields() {
        let (_dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        shards.vindex_create("rowdocs", 4, 4, 1).await.unwrap();
        let vec = [1.0f32, 0.0, 0.5, 2.0];
        let set = |id: &'static str, payload: Option<&'static [u8]>| {
            let mut a = vec![
                Bytes::from_static(b"rowdocs"),
                Bytes::from_static(id.as_bytes()),
                vec_arg(&vec),
            ];
            if let Some(p) = payload {
                a.push(Bytes::from_static(b"PAYLOAD"));
                a.push(Bytes::from_static(p));
            }
            a
        };
        assert_eq!(
            skeg_vset(&set("1", Some(b"lang=it")), &shards, tenant, None).await,
            Frame::Simple("OK".into())
        );
        assert_eq!(
            skeg_vset(&set("2", Some(b"")), &shards, tenant, None).await,
            Frame::Simple("OK".into())
        );
        assert_eq!(
            skeg_vset(&set("3", None), &shards, tenant, None).await,
            Frame::Simple("OK".into())
        );
        let incarnation = match skeg_vindex_info(b"rowdocs", &shards, tenant).await {
            Frame::Map(fields) => fields
                .into_iter()
                .find(|(k, _)| {
                    matches!(k, Frame::Bulk(b) if &b[..] == b"incarnation")
                        || matches!(k, Frame::Simple(s) if s == "incarnation")
                })
                .map(|(_, v)| v)
                .expect("INFO names the incarnation"),
            other => panic!("INFO: {other:?}"),
        };
        assert!(
            matches!(incarnation, Frame::Bulk(ref b) if b.len() == 32),
            "{incarnation:?}"
        );

        let row = |id: &str, word: &str| args(&["rowdocs", id, word]);
        let raw = vec_arg(&vec);
        let Frame::Array(one) = skeg_vget(&row("1", "WITHPAYLOAD"), &shards, tenant).await else {
            panic!("not an array");
        };
        assert_eq!(one[0], Frame::Bulk(raw.clone()));
        assert_eq!(one[1], Frame::Bulk(Bytes::from_static(b"lang=it")));
        assert!(
            matches!(one[2], Frame::Bulk(ref v) if std::str::from_utf8(v).unwrap().parse::<u64>().unwrap() > 0)
        );
        assert_eq!(one[3], incarnation);
        assert_eq!(one.len(), 4);

        // The word in any case; an empty payload is an empty bulk, none is Null.
        let Frame::Array(two) = skeg_vget(&row("2", "withpayload"), &shards, tenant).await else {
            panic!("not an array");
        };
        assert_eq!(two[1], Frame::Bulk(Bytes::new()));
        let Frame::Array(three) = skeg_vget(&row("3", "WithPayload"), &shards, tenant).await else {
            panic!("not an array");
        };
        assert_eq!(three[1], Frame::Null);

        // No live row: three Nulls and the incarnation.
        assert_eq!(
            skeg_vget(&row("9", "WITHPAYLOAD"), &shards, tenant).await,
            Frame::Array(vec![
                Frame::Null,
                Frame::Null,
                Frame::Null,
                incarnation.clone()
            ])
        );

        // The plain form is the vector alone, as before.
        assert_eq!(
            skeg_vget(&args(&["rowdocs", "1"]), &shards, tenant).await,
            Frame::Bulk(raw)
        );
        assert_eq!(
            skeg_vget(&args(&["rowdocs", "9"]), &shards, tenant).await,
            Frame::Null
        );
    }

    /// A WITHPAYLOAD read of `docs` `id` whose first two re-checks see an
    /// overwrite and whose third sees `last`.
    async fn third_recheck_sees(
        shards: &ShardSet,
        name: &'static str,
        id: u64,
        last: impl std::future::Future<Output = ()>,
    ) -> Frame {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, search_reached_or_ended,
        };
        let key = id.to_string();
        let tenant = TenantId::ZERO;
        let write = |seed: f32| {
            let shards = shards.clone();
            async move {
                let set = skeg_vset(
                    &[
                        Bytes::from_static(name.as_bytes()),
                        Bytes::from(id.to_string()),
                        vec_arg(&[1.0, seed, 0.0, 1.0]),
                        Bytes::from_static(b"PAYLOAD"),
                        Bytes::from(format!("n={seed}")),
                    ],
                    &shards,
                    tenant,
                    None,
                )
                .await;
                assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
            }
        };
        write(0.0).await;
        arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
        let mut reader = tokio::spawn({
            let shards = shards.clone();
            async move {
                let a = [
                    Bytes::from_static(name.as_bytes()),
                    Bytes::from(id.to_string()),
                    Bytes::from_static(b"WITHPAYLOAD"),
                ];
                skeg_vget(&a, &shards, tenant).await
            }
        });
        for attempt in 1..=2u8 {
            search_reached_or_ended(SearchFailpoint::RowReadBeforeRecheck, name, &mut reader)
                .await
                .unwrap();
            arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
            write(f32::from(attempt)).await;
            release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
            search_reached_or_ended(SearchFailpoint::PayloadReadHolds, &key, &mut reader)
                .await
                .unwrap();
            arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
            release_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
        }
        search_reached_or_ended(SearchFailpoint::RowReadBeforeRecheck, name, &mut reader)
            .await
            .unwrap();
        last.await;
        release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
        reader.await.unwrap()
    }

    /// A fault in the last re-check is answered as the fault, not BUSY.
    #[tokio::test]
    async fn a_fault_in_the_last_recheck_is_answered_as_the_fault_not_as_busy() {
        let name = "recheck-fault";
        let (dir, shards) = explain_fixture_named("disk", name).await;
        let reply = third_recheck_sees(&shards, name, 7_200_001, async {
            assert!(shards.control_handle().evict(0, name).await.unwrap());
            let graph = walkdir_find(
                &dir.path().join("shard-0").join(format!("vindex-{name}")),
                "graph.vmn",
            )
            .or_else(|| walkdir_find(dir.path(), "graph.vmn"))
            .expect("a base graph on disk");
            std::fs::write(&graph, b"not a graph").unwrap();
        })
        .await;
        let Frame::Error(message) = reply else {
            panic!("a corrupt index must fail the read, got {reply:?}");
        };
        assert!(message.starts_with("ERR [INDEX_FAULT]"), "{message}");
    }

    /// Three changed re-checks: BUSY with the read's reason; VSEARCH's unchanged.
    #[tokio::test]
    async fn a_row_that_keeps_changing_answers_busy_with_its_own_reason() {
        let name = "recheck-busy";
        let (_dir, shards) = explain_fixture_named("flat", name).await;
        let s2 = shards.clone();
        let reply = third_recheck_sees(&shards, name, 7_200_002, async move {
            let set = skeg_vset(
                &[
                    Bytes::from_static(name.as_bytes()),
                    Bytes::from_static(b"7200002"),
                    vec_arg(&[1.0, 9.0, 0.0, 1.0]),
                ],
                &s2,
                TenantId::ZERO,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
        })
        .await;
        assert_eq!(
            reply,
            Frame::Error(
                "BACKPRESSURE [BUSY] the row changed during each of 3 reads; retry".into()
            )
        );
        assert_eq!(
            Frame::Error(crate::admission::AdmissionError::Busy.wire_message()),
            shard_error(&crate::shard::ShardError::Busy, TenantId::ZERO),
            "the search queue's own reply is unchanged"
        );
    }

    /// The WITHPAYLOAD reservation covers its largest reply.
    #[test]
    fn the_vget_withpayload_reservation_covers_its_largest_reply() {
        let worst = Frame::Array(vec![
            Frame::Bulk(Bytes::from(vec![0u8; MAX_VGET_VECTOR_BYTES])),
            Frame::Bulk(Bytes::from(vec![0u8; MAX_PAYLOAD_BYTES])),
            Frame::Bulk(Bytes::from(u64::MAX.to_string())),
            Frame::Bulk(Bytes::from(format!("{:032x}", u128::MAX))),
        ]);
        assert!(frame_upper_bound(&worst) <= vget_row_reply_upper_bound());
        let cmd = Command::SkegVget {
            args: args(&["d", "1", "WITHPAYLOAD"]),
        };
        assert_eq!(reply_upper_bound(&cmd), Some(vget_row_reply_upper_bound()));
        let plain = Command::SkegVget {
            args: args(&["d", "1"]),
        };
        assert_eq!(reply_upper_bound(&plain), Some(vget_reply_upper_bound()));
    }

    #[tokio::test]
    async fn a_registered_index_that_will_not_open_is_not_reported_as_missing() {
        // `get_or_reopen` answered one `None`
        // for "never had it" and "have it, cannot open it", and every
        // handler turned that into NotFound, a permanent client error for
        // what is the server's fault. Reproduced: disk index, eviction,
        // graph.vmn corrupted, VGET said not found. VINDEX.INFO already
        // told the two apart; now the reopen does, for every command.
        let (dir, shards) = explain_fixture("disk").await;
        let tenant = TenantId::ZERO;
        assert!(shards.control_handle().evict(0, "docs").await.unwrap());
        // The base graph lives under the index directory's live slot.
        let graph = walkdir_find(&dir.path().join("shard-0").join("vindex-docs"), "graph.vmn")
            .or_else(|| walkdir_find(dir.path(), "graph.vmn"))
            .expect("a base graph on disk");
        std::fs::write(&graph, b"not a graph").unwrap();
        for (what, reply) in [
            (
                "VGET",
                skeg_vget(&args(&["docs", "1"]), &shards, tenant).await,
            ),
            (
                "VSEARCH",
                skeg_vsearch(
                    &[
                        Bytes::from_static(b"docs"),
                        Bytes::from_static(b"1"),
                        Bytes::from_static(b"0"),
                        vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                    ],
                    &shards,
                    tenant,
                )
                .await,
            ),
        ] {
            let Frame::Error(message) = reply else {
                panic!("{what} on a corrupt index must fail, got {reply:?}");
            };
            assert!(
                !message.contains("not found"),
                "{what}: a corrupt index is not a missing one: {message}"
            );
            assert!(
                message.contains("did not open") || message.contains("registered"),
                "{what}: the error says the index is there and broken: {message}"
            );
        }
    }

    /// The first file named `name` under `root`, walking subdirectories.
    fn walkdir_find(root: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
        let entries = std::fs::read_dir(root).ok()?;
        let mut dirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.file_name().is_some_and(|f| f == name) {
                return Some(path);
            }
        }
        dirs.into_iter().find_map(|d| walkdir_find(&d, name))
    }

    #[tokio::test]
    async fn an_authenticated_tenant_reads_its_public_index_names_in_errors() {
        // The shard works with `<tenant>::docs`
        // and the message carried it as is; the client that named `docs`
        // read a name it never wrote. The wire descopes through the inverse
        // of the helper that scoped it.
        let (_dir, shards) = fresh_shards().await;
        let tenant = tid_from_name("acme");
        let created =
            skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        let set = skeg_vset(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"1"),
                vec_arg(&[1.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
            None,
        )
        .await;
        assert!(
            matches!(set, Frame::Error(ref e) if e == "ERR [DIM_MISMATCH] vector dim mismatch: index 'docs' expects 4, got 3 (SKEG.VINDEX.INFO docs)"),
            "{set:?}"
        );
        let searched = skeg_vsearch(
            &[
                Bytes::from_static(b"nope"),
                Bytes::from_static(b"1"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 0.0]),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(searched, Frame::Error(ref e) if e == "ERR [NOT_FOUND] vindex 'nope' not found; SKEG.VINDEX.LIST lists the indexes you can see"),
            "{searched:?}"
        );
        let again = skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        assert!(
            matches!(again, Frame::Error(ref e) if e == "ERR [EXISTS] vindex 'docs' already exists"),
            "{again:?}"
        );
        // And nothing in any of them names the tenant.
        for reply in [set, searched, again] {
            let Frame::Error(e) = reply else {
                unreachable!()
            };
            assert!(!e.contains("::"), "{e}");
        }
    }

    /// A two-shard disk index with rows on both shards, consolidated (so each
    /// shard has a base graph on disk) and evicted, ready to be damaged.
    async fn two_shard_index_evicted(dir: &std::path::Path, tenant: TenantId) -> ShardSet {
        let shards = ShardSet::open(dir, 2).unwrap();
        let created =
            skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        let mut on = [false, false];
        for id in 1..200u64 {
            let shard = crate::shard::shard_for(&id.to_le_bytes(), 2);
            if on[shard] {
                continue;
            }
            let set = skeg_vset(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from(id.to_string()),
                    vec_arg(&[1.0, 0.0, 0.0, id as f32]),
                ],
                &shards,
                tenant,
                None,
            )
            .await;
            assert!(matches!(set, Frame::Simple(ref s) if s == "OK"), "{set:?}");
            on[shard] = true;
            if on == [true, true] {
                break;
            }
        }
        let consolidated = skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await;
        assert!(
            matches!(consolidated, Frame::Simple(ref s) if s == "OK"),
            "{consolidated:?}"
        );
        assert!(
            shards
                .control_handle()
                .evict(tenant_u128(tenant), "docs")
                .await
                .unwrap()
        );
        shards
    }

    fn shard_dir(root: &std::path::Path, shard: usize) -> std::path::PathBuf {
        let dir = root.join(format!("shard-{shard}"));
        assert!(dir.is_dir(), "{}", dir.display());
        dir
    }

    #[tokio::test]
    async fn a_shard_that_never_had_the_index_does_not_hide_a_shard_whose_copy_is_corrupt() {
        // VSEARCH kept the first error by shard
        // order, so a shard that never had the index (NotFound) hid a shard
        // whose copy will not open behind "not found". The most severe
        // error wins, in either order.
        for (absent, corrupt) in [(0usize, 1usize), (1, 0)] {
            let dir = TempDir::new().unwrap();
            let tenant = TenantId::ZERO;
            let shards = two_shard_index_evicted(dir.path(), tenant).await;
            // Absence: the registry entry is gone. Corruption: the base graph
            // is not a graph.
            std::fs::remove_file(shard_dir(dir.path(), absent).join("vindexes.registry")).unwrap();
            let graph = walkdir_find(
                &shard_dir(dir.path(), corrupt).join("vindex-docs"),
                "graph.vmn",
            )
            .expect("a base graph");
            std::fs::write(&graph, b"not a graph").unwrap();
            let reply = skeg_vsearch(
                &[
                    Bytes::from_static(b"docs"),
                    Bytes::from_static(b"1"),
                    Bytes::from_static(b"0"),
                    vec_arg(&[1.0, 0.0, 0.0, 1.0]),
                ],
                &shards,
                tenant,
            )
            .await;
            let Frame::Error(message) = reply else {
                panic!("absent on {absent}, corrupt on {corrupt}: must fail, got {reply:?}");
            };
            assert!(
                message.contains("cannot be opened") && !message.contains("not found"),
                "absent on {absent}, corrupt on {corrupt}: the corruption wins: {message}"
            );
        }
    }

    #[tokio::test]
    async fn a_corrupt_index_of_an_authenticated_tenant_is_named_publicly() {
        // The reopen failure travelled as a
        // string with the shard's scoped name, and the storage error reached
        // the client as `<tenant-hex>::docs`.
        let (dir, shards) = fresh_shards().await;
        let tenant = tid_from_name("acme");
        let created =
            skeg_vindex_create(&args(&["docs", "4", "tq2", "disk"]), &shards, tenant).await;
        assert!(
            matches!(created, Frame::Simple(ref s) if s == "OK"),
            "{created:?}"
        );
        assert!(
            shards
                .control_handle()
                .evict(tenant_u128(tenant), "docs")
                .await
                .unwrap()
        );
        let graph = walkdir_find(dir.path(), "graph.vmn").expect("a base graph");
        std::fs::write(&graph, b"not a graph").unwrap();
        for (what, reply) in [
            (
                "VGET",
                skeg_vget(&args(&["docs", "1"]), &shards, tenant).await,
            ),
            (
                "VSEARCH",
                skeg_vsearch(
                    &[
                        Bytes::from_static(b"docs"),
                        Bytes::from_static(b"1"),
                        Bytes::from_static(b"0"),
                        vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                    ],
                    &shards,
                    tenant,
                )
                .await,
            ),
            (
                "VINDEX.INFO",
                skeg_vindex_info(b"docs", &shards, tenant).await,
            ),
        ] {
            let Frame::Error(message) = reply else {
                panic!("{what}: must fail, got {reply:?}");
            };
            assert!(
                message.starts_with("ERR [INDEX_FAULT] storage error: vindex 'docs' "),
                "{what}: {message}"
            );
            assert!(message.contains("cannot be opened"), "{what}: {message}");
            assert!(
                !message.contains("::"),
                "{what}: no scope on the wire: {message}"
            );
        }
    }

    #[test]
    fn the_coordinator_verdicts_render_typed_with_the_public_name_and_a_remedy() {
        // Two verdicts the coordinator reaches on its
        // own, from the identities the shards answered with. Neither names
        // a path; the legacy one names what to do.
        let tenant = tid_from_name("acme");
        let scoped = scoped_vindex_name(tenant, "docs");
        let Frame::Error(inconsistent) = shard_error(
            &crate::shard::ShardError::IndexInconsistent {
                index: scoped.clone(),
            },
            tenant,
        ) else {
            panic!("an error frame");
        };
        assert_eq!(
            inconsistent,
            "ERR [INDEX_FAULT] storage error: the shards hold different incarnations or configurations \
             of vindex 'docs'"
        );
        let Frame::Error(legacy) = shard_error(
            &crate::shard::ShardError::IndexPredatesGenerations {
                index: scoped.clone(),
                convertible: false,
            },
            tenant,
        ) else {
            panic!("an error frame");
        };
        assert_eq!(
            legacy,
            "ERR [INDEX_FAULT] storage error: vindex 'docs' predates index generations: its copies cannot \
             be certified as one index; a store holding it opens only read-only: load its \
             rows from their source into a new store"
        );
        let Frame::Error(of07) = shard_error(
            &crate::shard::ShardError::IndexPredatesGenerations {
                index: scoped.clone(),
                convertible: true,
            },
            tenant,
        ) else {
            panic!("an error frame");
        };
        assert_eq!(
            of07,
            "ERR [INDEX_FAULT] storage error: vindex 'docs' predates index generations: its copies cannot \
             be certified as one index; a store holding it opens only read-only: convert the store \
             offline into a new one with `skeg convert`"
        );
        for (form, line) in [
            (
                crate::shard::LegacyForm::Of07,
                "ERR [NEEDS_CONVERSION] storage error: vindex 'docs' was written by an older skeg and takes \
                 no writes; convert the store offline into a new one with `skeg convert`",
            ),
            (
                crate::shard::LegacyForm::Rewritten,
                "ERR [NEEDS_CONVERSION] storage error: vindex 'docs' predates index generations in a layout \
                 0.7 did not write and takes no writes; `skeg convert` does not read it: load its rows \
                 from their source into a new store",
            ),
            (
                crate::shard::LegacyForm::Unversioned,
                "ERR [NEEDS_CONVERSION] storage error: vindex 'docs' has a delta log that records no row \
                 versions and takes no writes; `skeg convert` does not read it: load its rows from their \
                 source into a new store",
            ),
        ] {
            let Frame::Error(got) = shard_error(
                &crate::shard::ShardError::IndexNeedsConversion {
                    index: scoped.clone(),
                    form,
                },
                tenant,
            ) else {
                panic!("an error frame");
            };
            assert_eq!(got, line, "{form:?}");
        }
    }

    #[test]
    fn a_name_outside_the_tenants_scope_is_redacted_not_shown() {
        // The descope fell open and returned
        // another tenant's scoped name as it was.
        let mine = tid_from_name("acme");
        let other = tid_from_name("globex");
        assert_eq!(
            public_vindex_name(mine, &scoped_vindex_name(mine, "docs")),
            "docs"
        );
        let leaked = public_vindex_name(mine, &scoped_vindex_name(other, "secret"));
        assert_eq!(leaked, "<redacted>");
        assert!(!leaked.contains("secret") && !leaked.contains("::"));
        assert_eq!(public_vindex_name(TenantId::ZERO, "docs"), "docs");
    }

    #[tokio::test]
    async fn a_healthy_shard_plus_an_absent_one_is_an_incomplete_index_not_a_missing_one() {
        // The fan-out did not correlate NotFound
        // with the shards that served, so a healthy shard plus an absent one
        // answered "not found", the server's inconsistent state blamed on
        // the client. Both orders; and all absent is still "not found".
        for absent in [0usize, 1usize] {
            let dir = TempDir::new().unwrap();
            let tenant = TenantId::ZERO;
            let shards = two_shard_index_evicted(dir.path(), tenant).await;
            std::fs::remove_file(shard_dir(dir.path(), absent).join("vindexes.registry")).unwrap();
            let query = [
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"1"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 1.0]),
            ];
            let Frame::Error(message) = skeg_vsearch(&query, &shards, tenant).await else {
                panic!("absent on {absent}: a partial index must not be served");
            };
            assert_eq!(
                message,
                "ERR [INDEX_FAULT] storage error: vindex 'docs' is held by 1 of 2 shards; a partial index is \
                 neither served nor reported as missing",
                "absent on {absent}"
            );
            // Maintenance fans out the same way: Done on one shard, absent on
            // the other, is incomplete too.
            let Frame::Error(message) =
                skeg_vindex_consolidate(&args(&["docs"]), &shards, tenant).await
            else {
                panic!("absent on {absent}: consolidate over a partial index must not say OK");
            };
            assert!(
                message.contains("held by 1 of 2 shards"),
                "absent on {absent}: {message}"
            );
            assert!(
                !message.contains("not found"),
                "absent on {absent}: {message}"
            );
        }
        // All absent: a missing index, the client's to notice.
        let dir = TempDir::new().unwrap();
        let tenant = TenantId::ZERO;
        let shards = two_shard_index_evicted(dir.path(), tenant).await;
        for shard in 0..2 {
            std::fs::remove_file(shard_dir(dir.path(), shard).join("vindexes.registry")).unwrap();
        }
        let reply = skeg_vsearch(
            &[
                Bytes::from_static(b"docs"),
                Bytes::from_static(b"1"),
                Bytes::from_static(b"0"),
                vec_arg(&[1.0, 0.0, 0.0, 1.0]),
            ],
            &shards,
            tenant,
        )
        .await;
        assert!(
            matches!(reply, Frame::Error(ref e) if e == "ERR [NOT_FOUND] vindex 'docs' not found; SKEG.VINDEX.LIST lists the indexes you can see"),
            "{reply:?}"
        );
    }

    #[tokio::test]
    async fn an_unreadable_registry_says_the_state_is_unknown_and_shows_no_path() {
        // With the registry corrupt, an index that
        // was never created was reported as "registered but cannot be
        // opened", a false statement, with the registry's absolute path in
        // the message. Presence is unknown, and the diagnosis stays in the
        // log.
        let (dir, shards) = fresh_shards().await;
        let tenant = TenantId::ZERO;
        let registry = shard_dir(dir.path(), 0).join("vindexes.registry");
        std::fs::write(
            &registry,
            b"SKEGREG\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        )
        .unwrap();
        for (what, reply) in [
            (
                "VGET",
                skeg_vget(&args(&["never-created", "1"]), &shards, tenant).await,
            ),
            (
                "VSEARCH",
                skeg_vsearch(
                    &[
                        Bytes::from_static(b"never-created"),
                        Bytes::from_static(b"1"),
                        Bytes::from_static(b"0"),
                        vec_arg(&[1.0, 0.0, 0.0, 0.0]),
                    ],
                    &shards,
                    tenant,
                )
                .await,
            ),
            (
                "VINDEX.INFO",
                skeg_vindex_info(b"never-created", &shards, tenant).await,
            ),
        ] {
            let Frame::Error(message) = reply else {
                panic!("{what}: must fail, got {reply:?}");
            };
            assert_eq!(
                message,
                "ERR [INDEX_FAULT] storage error: whether vindex 'never-created' exists cannot be determined",
                "{what}"
            );
            assert!(!message.contains("registered"), "{what}: {message}");
            assert!(
                !message.contains('/'),
                "{what}: no path on the wire: {message}"
            );
        }
    }

    /// A DEL naming a reserved key among plain ones deletes none of them: the
    /// refusal comes before the first delete. A user key that begins with a
    /// payload marker is reserved: stored under its owner, it is that
    /// owner's blob key.
    #[tokio::test]
    async fn a_del_naming_a_reserved_key_deletes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let _ = kv_set(&args(&["a", "1"]), &shards, TenantId::ZERO, None).await;
        let _ = kv_set(&args(&["b", "2"]), &shards, TenantId::ZERO, None).await;
        let mut reserved = b"\0vpdocs".to_vec();
        reserved.extend_from_slice(&7u64.to_le_bytes());
        let keys = [
            Bytes::from_static(b"a"),
            Bytes::from(reserved),
            Bytes::from_static(b"b"),
        ];
        let f = kv_del(&keys, &shards, TenantId::ZERO).await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("reserved")),
            "{f:?}"
        );
        assert!(
            matches!(kv_get(&args(&["a"]), &shards, TenantId::ZERO, None).await, Frame::Bulk(ref v) if &v[..] == b"1")
        );
        assert!(
            matches!(kv_get(&args(&["b"]), &shards, TenantId::ZERO, None).await, Frame::Bulk(ref v) if &v[..] == b"2")
        );
        shards.shutdown().await.unwrap();
    }
}

/// HELLO AUTH on the real dispatcher: a refusal changes none of the five
/// fields of the session.
#[cfg(test)]
mod command_auth_tests {
    use super::*;
    use skeg_resp3::{HelloArgs, ProtoVersion};

    struct Backend {
        strict: bool,
    }
    fn owner() -> TenantId {
        TenantId::from_bytes([1; 16])
    }
    impl TenantBackend for Backend {
        fn verify_login(&self, user: &str, password: &[u8]) -> Option<TenantId> {
            (user == "u" && password == b"valid-password").then(owner)
        }
        fn has_tenant(&self, id: TenantId) -> bool {
            id == owner()
        }
        fn anonymous_policy(&self) -> AnonymousPolicy {
            if self.strict {
                AnonymousPolicy::Strict
            } else {
                AnonymousPolicy::Lenient
            }
        }
    }

    fn hello(version: u8, user: &str, password: &str) -> Command {
        Command::Hello(HelloArgs {
            protover: Some(version),
            auth: Some((user.into(), password.into())),
            setname: Some("replacement-name".into()),
        })
    }

    #[tokio::test]
    async fn missing_backend_refuses_auth_before_changing_protocol_or_client_name() {
        let dir = tempfile::tempdir().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 1).unwrap();
        let mut failures: Vec<String> = Vec::new();
        for original in [ProtoVersion::Resp2, ProtoVersion::Resp3] {
            let requested = if original == ProtoVersion::Resp2 {
                3
            } else {
                2
            };
            let mut state = ConnectionState::new(42);
            state.version = original;
            state.name = Some("original-name".into());
            let mut tenant = TenantId::ZERO;
            let mut authenticated = false;
            let reply = dispatch_command(
                hello(requested, "u", "unique-rejected-secret"),
                &mut state,
                &mut tenant,
                &mut authenticated,
                &shards,
                None,
                Peer::UNKNOWN,
                None,
            )
            .await;
            // Collect both directions before failing. No peer IP here: the
            // test targets dispatch/state, not the process-global throttle.
            if !matches!(&reply, Frame::Error(message) if message.contains("without --tenant-auth"))
            {
                failures.push(format!(
                    "{original:?}: AUTH without backend was not refused"
                ));
            }
            if state.version != original {
                failures.push(format!("{original:?}: protocol changed"));
            }
            if state.name.as_deref() != Some("original-name") {
                failures.push(format!("{original:?}: client name changed"));
            }
            if state.id != 42 || !tenant.is_zero() || authenticated {
                failures.push(format!("{original:?}: session identity changed"));
            }
            if format!("{reply:?}").contains("unique-rejected-secret") {
                failures.push("password exposed".into());
            }
        }
        shards.shutdown().await.unwrap();
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }

    #[tokio::test]
    async fn rejected_reauthentication_preserves_every_session_field() {
        let dir = tempfile::tempdir().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 1).unwrap();
        let mut failures: Vec<String> = Vec::new();
        for strict in [false, true] {
            let backend: Arc<dyn TenantBackend> = Arc::new(Backend { strict });
            for original in [ProtoVersion::Resp2, ProtoVersion::Resp3] {
                let version = if original == ProtoVersion::Resp2 {
                    2
                } else {
                    3
                };
                let requested = if version == 2 { 3 } else { 2 };
                let mut state = ConnectionState::new(42);
                let mut tenant = TenantId::ZERO;
                let mut authenticated = false;
                let login = dispatch_command(
                    hello(version, "u", "valid-password"),
                    &mut state,
                    &mut tenant,
                    &mut authenticated,
                    &shards,
                    Some(&backend),
                    Peer::UNKNOWN,
                    None,
                )
                .await;
                assert!(matches!(login, Frame::Map(_)), "positive login failed");
                assert_eq!(tenant, owner());
                assert!(authenticated);
                state.name = Some("original-name".into());
                let reply = dispatch_command(
                    hello(requested, "other-user", "unique-rejected-secret"),
                    &mut state,
                    &mut tenant,
                    &mut authenticated,
                    &shards,
                    Some(&backend),
                    Peer::UNKNOWN,
                    None,
                )
                .await;
                if !matches!(&reply, Frame::Error(message) if message.starts_with("WRONGPASS")) {
                    failures.push("failed credentials were admitted".into());
                }
                if tenant != owner() || !authenticated {
                    failures.push("failed reauth changed identity".into());
                }
                if state.version != original {
                    failures.push("failed reauth changed protocol".into());
                }
                if state.name.as_deref() != Some("original-name") || state.id != 42 {
                    failures.push("failed reauth changed connection metadata".into());
                }
                if format!("{reply:?}").contains("unique-rejected-secret") {
                    failures.push("password exposed".into());
                }
            }
        }
        shards.shutdown().await.unwrap();
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }
    #[tokio::test]
    async fn rejected_initial_login_preserves_protocol_name_and_anonymous_identity() {
        let dir = tempfile::tempdir().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 1).unwrap();
        let mut failures: Vec<String> = Vec::new();
        for strict in [false, true] {
            let backend: Arc<dyn TenantBackend> = Arc::new(Backend { strict });
            let attempts: &[bool] = if strict { &[true, false] } else { &[true] };
            for with_auth in attempts {
                for original in [ProtoVersion::Resp2, ProtoVersion::Resp3] {
                    let requested = if original == ProtoVersion::Resp2 {
                        3
                    } else {
                        2
                    };
                    let mut state = ConnectionState::new(42);
                    state.version = original;
                    state.name = Some("original-name".into());
                    let mut tenant = TenantId::ZERO;
                    let mut authenticated = false;
                    let cmd = if *with_auth {
                        hello(requested, "u", "unique-rejected-secret")
                    } else {
                        Command::Hello(HelloArgs {
                            protover: Some(requested),
                            auth: None,
                            setname: Some("replacement-name".into()),
                        })
                    };
                    let reply = dispatch_command(
                        cmd,
                        &mut state,
                        &mut tenant,
                        &mut authenticated,
                        &shards,
                        Some(&backend),
                        Peer::UNKNOWN,
                        None,
                    )
                    .await;
                    let expected = if *with_auth { "WRONGPASS" } else { "NOAUTH" };
                    if !matches!(&reply, Frame::Error(message) if message.starts_with(expected)) {
                        failures.push("initial login was not refused as required".into());
                    }
                    if !tenant.is_zero() || authenticated {
                        failures.push("failed initial login changed identity".into());
                    }
                    if state.version != original {
                        failures.push("failed initial login changed protocol".into());
                    }
                    if state.name.as_deref() != Some("original-name") || state.id != 42 {
                        failures.push("failed initial login changed metadata".into());
                    }
                }
            }
        }
        shards.shutdown().await.unwrap();
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }
}

#[cfg(test)]
mod command_qos_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Unavailable {
        admin: bool,
        mutations: AtomicUsize,
    }
    fn id() -> TenantId {
        TenantId::from_bytes([1; 16])
    }
    impl TenantBackend for Unavailable {
        fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
            Some(id())
        }
        fn has_tenant(&self, t: TenantId) -> bool {
            t == id()
        }
        fn is_admin(&self, _: TenantId) -> bool {
            self.admin
        }
        fn resolve_tenant(&self, name: &str) -> Option<TenantId> {
            (name == "acme").then(id)
        }
        fn set_qos(&self, _: TenantId, _: crate::TenantQos) -> Result<(), crate::QuotaAdminError> {
            self.mutations.fetch_add(1, Ordering::SeqCst);
            Err(crate::QuotaAdminError::Unsupported)
        }
    }
    fn args(parts: &[&str]) -> Vec<Bytes> {
        parts
            .iter()
            .map(|x| Bytes::copy_from_slice(x.as_bytes()))
            .collect()
    }
    #[test]
    fn unavailable_qos_get_is_not_reported_as_unlimited_enforcement() {
        let backend: Arc<dyn TenantBackend> = Arc::new(Unavailable {
            admin: true,
            mutations: AtomicUsize::new(0),
        });
        let reply = skeg_qos_get(&args(&["acme"]), Caller::signed_in(id()), Some(&backend));
        assert!(
            matches!(&reply, Frame::Error(message) if message.contains("support")),
            "unavailable QoS returned success: {reply:?}"
        );
    }
    #[test]
    fn unavailable_qos_set_is_explicitly_refused() {
        let observed = Arc::new(Unavailable {
            admin: true,
            mutations: AtomicUsize::new(0),
        });
        let backend: Arc<dyn TenantBackend> = observed.clone();
        let reply = skeg_qos_set(
            &args(&["acme", "1", "2", "3"]),
            Caller::signed_in(id()),
            Some(&backend),
        );
        assert!(
            matches!(&reply, Frame::Error(message) if message.contains("support")),
            "unavailable QoS SET returned success: {reply:?}"
        );
        assert_eq!(
            observed.mutations.load(Ordering::SeqCst),
            0,
            "the mutator of a backend without QoS was called"
        );
    }
    #[tokio::test]
    async fn ordinary_tenant_does_not_reach_the_qos_mutator() {
        let observed = Arc::new(Unavailable {
            admin: false,
            mutations: AtomicUsize::new(0),
        });
        let backend: Arc<dyn TenantBackend> = observed.clone();
        let dir = tempfile::tempdir().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::Int8, 1).unwrap();
        let mut state = ConnectionState::new(1);
        let mut tenant = id();
        let mut authenticated = true;
        let mut replies = Vec::new();
        for command in [
            Command::SkegQosGet {
                args: args(&["acme"]),
            },
            Command::SkegQosSet {
                args: args(&["acme", "1", "2", "3"]),
            },
        ] {
            replies.push(
                dispatch_command(
                    command,
                    &mut state,
                    &mut tenant,
                    &mut authenticated,
                    &shards,
                    Some(&backend),
                    Peer::UNKNOWN,
                    None,
                )
                .await,
            );
        }
        shards.shutdown().await.unwrap();
        for reply in replies {
            assert!(
                matches!(reply, Frame::Error(ref message) if message.contains("admin")),
                "wrong refusal: {reply:?}"
            );
        }
        assert_eq!(
            observed.mutations.load(Ordering::SeqCst),
            0,
            "unauthorized mutation invoked backend"
        );
    }

    /// A backend that stores `QoS`: the commands reach it, and what was set is
    /// what is read back.
    struct Available {
        stored: std::sync::Mutex<Option<crate::TenantQos>>,
        mutations: AtomicUsize,
    }
    impl TenantBackend for Available {
        fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
            Some(id())
        }
        fn has_tenant(&self, t: TenantId) -> bool {
            t == id()
        }
        fn is_admin(&self, _: TenantId) -> bool {
            true
        }
        fn resolve_tenant(&self, name: &str) -> Option<TenantId> {
            (name == "acme").then(id)
        }
        fn supports_qos(&self) -> bool {
            true
        }
        fn qos(&self, _: TenantId) -> crate::TenantQos {
            self.stored.lock().unwrap().unwrap_or_default()
        }
        fn set_qos(
            &self,
            _: TenantId,
            qos: crate::TenantQos,
        ) -> Result<(), crate::QuotaAdminError> {
            self.mutations.fetch_add(1, Ordering::SeqCst);
            *self.stored.lock().unwrap() = Some(qos);
            Ok(())
        }
    }
    #[test]
    fn available_qos_is_set_and_read_back() {
        let observed = Arc::new(Available {
            stored: std::sync::Mutex::new(None),
            mutations: AtomicUsize::new(0),
        });
        let backend: Arc<dyn TenantBackend> = observed.clone();
        assert!(matches!(
            skeg_qos_set(
                &args(&["acme", "1", "*", "3"]),
                Caller::signed_in(id()),
                Some(&backend)
            ),
            Frame::Simple(_)
        ));
        assert_eq!(observed.mutations.load(Ordering::SeqCst), 1);
        let bulk = |s: &str| Frame::Bulk(Bytes::copy_from_slice(s.as_bytes()));
        assert_eq!(
            skeg_qos_get(&args(&["acme"]), Caller::signed_in(id()), Some(&backend)),
            Frame::Array(vec![bulk("1"), bulk("*"), bulk("3")])
        );
    }
}

#[cfg(test)]
mod command_scope_tests {
    use super::*;

    fn admin() -> TenantId {
        TenantId::from_bytes([9; 16])
    }
    struct Backend;
    impl TenantBackend for Backend {
        fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
            Some(admin())
        }
        fn has_tenant(&self, t: TenantId) -> bool {
            t == admin()
        }
        fn is_admin(&self, t: TenantId) -> bool {
            t == admin()
        }
    }
    fn local(channel: crate::AdminChannel) -> Peer {
        Peer {
            ip: Some("127.0.0.1".parse().unwrap()),
            admin_channel: channel,
        }
    }

    #[test]
    fn a_backend_admin_must_be_authenticated() {
        let backend: Arc<dyn TenantBackend> = Arc::new(Backend);
        assert!(
            !is_operator(admin(), false, Some(&backend), Peer::UNKNOWN),
            "admin id, not authenticated"
        );
        assert!(is_operator(admin(), true, Some(&backend), Peer::UNKNOWN));
        assert!(
            !is_operator(
                TenantId::ZERO,
                true,
                Some(&backend),
                local(crate::AdminChannel::Loopback)
            ),
            "the local channel does not stand in for the backend's admin"
        );
    }

    #[test]
    fn an_unknown_or_remote_peer_is_not_the_local_operator() {
        for ip in [
            None,
            Some("192.0.2.1"),
            Some("2001:db8::1"),
            Some("::ffff:192.0.2.1"),
        ] {
            let peer = Peer {
                ip: ip.map(|p| p.parse().unwrap()),
                admin_channel: crate::AdminChannel::Loopback,
            };
            assert!(!is_operator(TenantId::ZERO, false, None, peer), "{ip:?}");
        }
        for ip in ["127.0.0.1", "::1", "::ffff:127.0.0.1"] {
            let peer = Peer {
                ip: Some(ip.parse().unwrap()),
                admin_channel: crate::AdminChannel::Loopback,
            };
            assert!(is_operator(TenantId::ZERO, false, None, peer), "{ip}");
        }
        assert!(
            !is_operator(
                TenantId::ZERO,
                false,
                None,
                local(crate::AdminChannel::None)
            ),
            "no implicit local operator"
        );
    }
}

#[cfg(test)]
mod trained_code_contract_tests {
    use super::*;

    #[tokio::test]
    async fn trained_contract_if_not_exists_refuses_before_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("existing", 8, 5, 1).await.unwrap();
        assert!(shards.control_handle().evict(0, "existing").await.unwrap());
        // If INFO is reached it has to open this broken graph and report an
        // unreadable index. The type refusal must precede that work.
        std::fs::write(
            dir.path().join("shard-0/vindex-existing/g0/graph.vmn"),
            b"broken",
        )
        .unwrap();
        for kind in ["f32", "binary"] {
            let args = [
                "existing",
                "8",
                "KIND",
                kind,
                "BACKEND",
                "disk",
                "IFNOTEXISTS",
            ]
            .map(|s| Bytes::copy_from_slice(s.as_bytes()));
            let Frame::Error(message) = skeg_vindex_create(&args, &shards, TenantId::ZERO).await
            else {
                panic!("unsupported CREATE must be refused");
            };
            assert!(
                message.contains("not supported by the disk backend"),
                "INFO ran before validation: {message}"
            );
        }
        assert!(
            shards.vindex_info_scoped("existing").await.is_err(),
            "fixture must make a real INFO fail to reopen"
        );
        shards.shutdown().await.unwrap();
    }
}

#[cfg(all(test, feature = "tenant-auth"))]
mod tenant_delete_commit_tests {
    use super::*;
    use crate::failpoint::{WriteFailpoint as W, arm_at, disarm_at, fired_at};
    use skeg_tenant::auth::{Argon2Params, hash_password_with};

    fn int(n: i64) -> Frame {
        Frame::Integer(n)
    }

    /// A removal whose limits row was not saved is finished by the same
    /// command again, on a tenant whose logins are already gone: answered as
    /// done, never "unknown tenant".
    #[tokio::test]
    async fn tenant_delete_again_finishes_a_removal_left_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(&dir.path().join("data"), 1).unwrap();
        let auth = dir.path().join("auth.kdb");
        let mut store = skeg_tenant::AuthStore::open(&auth).unwrap();
        let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
        for (user, tenant) in [("admin", "admin"), ("u", "acme")] {
            store
                .upsert(user, skeg_tenant::TenantId::from_name(tenant), hash.clone())
                .unwrap();
        }
        store.save().unwrap();
        let be = crate::tenant_auth::AuthStoreBackend::open(&auth, false, Some("admin")).unwrap();
        let (admin, acme) = (
            be.resolve_tenant("admin").unwrap(),
            be.resolve_tenant("acme").unwrap(),
        );
        let limited = crate::quota::TenantLimits {
            max_vectors: Some(1),
            max_disk_bytes: None,
        };
        be.set_limits(acme, limited).unwrap();
        let backend: Arc<dyn TenantBackend> = be.clone();
        let name = [Bytes::from_static(b"acme")];

        let quotas = format!("{}.quotas", auth.display());
        arm_at(W::CredentialRename, &quotas);
        let first =
            skeg_tenant_delete(&name, &shards, Caller::signed_in(admin), Some(&backend)).await;
        disarm_at(W::CredentialRename, &quotas);
        assert!(fired_at(W::CredentialRename, &quotas));
        assert!(
            matches!(&first, Frame::Error(e) if e.contains("quota row left")),
            "{first:?}"
        );
        assert!(!be.has_tenant(acme));

        let again =
            skeg_tenant_delete(&name, &shards, Caller::signed_in(admin), Some(&backend)).await;
        assert_eq!(again, Frame::Array(vec![int(0), int(0), int(0)]));
        assert_eq!(
            be.limits(acme),
            crate::quota::TenantLimits::default(),
            "row left after the retry"
        );
        shards.shutdown().await.unwrap();
    }

    struct Setup {
        _dir: tempfile::TempDir,
        shards: ShardSet,
        auth: std::path::PathBuf,
        be: Arc<crate::tenant_auth::AuthStoreBackend>,
        backend: Arc<dyn TenantBackend>,
        admin: TenantId,
        acme: TenantId,
    }

    fn write_logins(auth: &std::path::Path, logins: &[(&str, &str)]) {
        let mut store = skeg_tenant::AuthStore::open(auth).unwrap();
        let hash = hash_password_with(b"pw", Argon2Params::default()).unwrap();
        for (user, tenant) in logins {
            store
                .upsert(
                    *user,
                    skeg_tenant::TenantId::from_name(tenant),
                    hash.clone(),
                )
                .unwrap();
        }
        store.save().unwrap();
    }

    fn setup() -> Setup {
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(&dir.path().join("data"), 1).unwrap();
        let auth = dir.path().join("auth.kdb");
        write_logins(&auth, &[("admin", "admin"), ("u", "acme")]);
        let be = crate::tenant_auth::AuthStoreBackend::open(&auth, false, Some("admin")).unwrap();
        let (admin, acme) = (
            be.resolve_tenant("admin").unwrap(),
            be.resolve_tenant("acme").unwrap(),
        );
        let backend: Arc<dyn TenantBackend> = be.clone();
        Setup {
            _dir: dir,
            shards,
            auth,
            be,
            backend,
            admin,
            acme,
        }
    }

    fn kv(parts: &[&str]) -> Vec<Bytes> {
        parts
            .iter()
            .map(|p| Bytes::copy_from_slice(p.as_bytes()))
            .collect()
    }

    fn admitted(s: &Setup) -> crate::tenant::AdmitGuard {
        s.backend
            .admit(crate::tenant::Admission {
                tenant: s.acme,
                op: crate::tenant::CommandKind::KvWrite,
                cost: 1,
            })
            .unwrap()
    }

    /// A write admitted before the removal lands before the erase: the
    /// removal waits for it, so nothing of the tenant is left once it answers.
    #[tokio::test]
    async fn tenant_delete_erases_after_the_commands_already_admitted() {
        let s = setup();
        assert_eq!(
            kv_set(&kv(&["early", "1"]), &s.shards, s.acme, Some(&s.backend)).await,
            Frame::ok()
        );
        let held = admitted(&s);
        let name = [Bytes::from_static(b"acme")];
        let delete = tenant_delete_within(
            &name,
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
            std::time::Duration::from_secs(10),
        );
        tokio::pin!(delete);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(200), &mut delete)
                .await
                .is_err(),
            "the removal answered while a command of the tenant was running"
        );
        // The admitted command's own write, then its end.
        assert_eq!(
            kv_set(&kv(&["late", "2"]), &s.shards, s.acme, Some(&s.backend)).await,
            Frame::ok()
        );
        drop(held);
        let done = delete.await;
        assert!(matches!(&done, Frame::Array(v) if v.len() == 3), "{done:?}");
        for key in ["early", "late"] {
            let got = kv_get(&kv(&[key]), &s.shards, s.acme, None).await;
            assert!(
                !matches!(got, Frame::Bulk(_)),
                "{key} left after the removal: {got:?}"
            );
        }
        s.shards.shutdown().await.unwrap();
    }

    /// An authenticated session of the removed tenant: its next command is
    /// refused, and a tenant created again under the name inherits nothing.
    #[tokio::test]
    async fn a_removed_tenants_session_is_refused_and_a_new_tenant_inherits_nothing() {
        let s = setup();
        assert_eq!(
            kv_set(&kv(&["k", "v"]), &s.shards, s.acme, Some(&s.backend)).await,
            Frame::ok()
        );
        let name = [Bytes::from_static(b"acme")];
        let done = skeg_tenant_delete(
            &name,
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
        )
        .await;
        assert!(matches!(&done, Frame::Array(_)), "{done:?}");

        let mut state = ConnectionState::new(0);
        let (mut tenant, mut authed) = (s.acme, true);
        let f = dispatch_command(
            Command::Ping(None),
            &mut state,
            &mut tenant,
            &mut authed,
            &s.shards,
            Some(&s.backend),
            Peer::UNKNOWN,
            None,
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.starts_with("NOAUTH")),
            "{f:?}"
        );

        write_logins(&s.auth, &[("u2", "acme")]);
        let again = skeg_tenant::AuthStore::open(&s.auth).unwrap();
        assert_eq!(
            again.get("u2").map(|r| *r.tenant.as_bytes()),
            Some(*s.acme.as_bytes())
        );
        let got = kv_get(&kv(&["k"]), &s.shards, s.acme, None).await;
        assert!(
            !matches!(got, Frame::Bulk(_)),
            "the new tenant inherited {got:?}"
        );
        s.shards.shutdown().await.unwrap();
    }

    /// A command that does not end within the wait: the removal answers an
    /// error, the tenant stays revoked and its data is not erased under the
    /// running command; the same command again, once it ended, finishes.
    #[tokio::test]
    async fn tenant_delete_past_its_wait_keeps_the_revocation_and_a_retry_finishes() {
        let s = setup();
        assert_eq!(
            kv_set(&kv(&["k", "v"]), &s.shards, s.acme, Some(&s.backend)).await,
            Frame::ok()
        );
        let held = admitted(&s);
        let name = [Bytes::from_static(b"acme")];
        let short = std::time::Duration::from_millis(100);
        let first = tenant_delete_within(
            &name,
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
            short,
        )
        .await;
        assert!(
            matches!(&first, Frame::Error(e) if e.contains("still running")),
            "{first:?}"
        );
        assert!(
            s.backend
                .admit(crate::tenant::Admission {
                    tenant: s.acme,
                    op: crate::tenant::CommandKind::KvRead,
                    cost: 1
                })
                .is_err()
        );
        assert!(
            matches!(
                kv_get(&kv(&["k"]), &s.shards, s.acme, None).await,
                Frame::Bulk(_)
            ),
            "erased under a running command"
        );
        drop(held);
        let again = tenant_delete_within(
            &name,
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
            short,
        )
        .await;
        assert!(matches!(&again, Frame::Array(_)), "{again:?}");
        assert!(!matches!(
            kv_get(&kv(&["k"]), &s.shards, s.acme, None).await,
            Frame::Bulk(_)
        ));
        s.shards.shutdown().await.unwrap();
    }

    use crate::failpoint::{
        PlacementFailpoint as P, arm_gate_at, fired_gate_at, release_gate_at, wait_reached,
    };

    /// A gate released however the test ends, so no parked task outlives it.
    struct Released(P, String);

    impl Drop for Released {
        fn drop(&mut self) {
            release_gate_at(self.0, &self.1);
        }
    }

    fn gate(fp: P, key: &str) -> Released {
        arm_gate_at(fp, key);
        Released(fp, key.to_owned())
    }

    /// A write failpoint disarmed however the test ends.
    struct Disarmed(W, String);

    impl Drop for Disarmed {
        fn drop(&mut self) {
            disarm_at(self.0, &self.1);
        }
    }

    fn failing_at(fp: W, key: &str) -> Disarmed {
        arm_at(fp, key);
        Disarmed(fp, key.to_owned())
    }

    /// Wait for `holds`, polled, at most 10 s.
    async fn until(what: &str, mut holds: impl FnMut() -> bool) {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while !holds() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "not within 10 s: {what}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    fn row(id: u64) -> Vec<f32> {
        (0..4).map(|j| ((id * 7 + j) as f32).sin() + 1.5).collect()
    }

    fn row_bytes(id: u64) -> Bytes {
        Bytes::from(
            row(id)
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    /// `shards` with the tenant's index `name` holding `rows` rows; its scoped
    /// name. Each test names its own, so no two share a gate key.
    async fn indexed(shards: &ShardSet, tenant: TenantId, name: &str, rows: u64) -> String {
        let scoped = scope_vindex_or_reject(tenant, name).unwrap();
        shards.vindex_create_scoped(&scoped, 4, 1, 1).await.unwrap();
        for id in 0..rows {
            shards
                .vset(&scoped, id, row(id), tenant_u128(tenant), None, None)
                .await
                .unwrap();
        }
        scoped
    }

    /// Nothing of the tenant left: no index, no router, no key, no admitted
    /// work, no disk charge, and the memory credit back at `reserved`, taken
    /// before the fixture made anything of the tenant.
    async fn nothing_left(s: &Setup, shards: &ShardSet, scoped: &str, reserved: u64) {
        let t = tenant_u128(s.acme);
        let prefix = &scoped[..scoped.rfind("::").unwrap() + 2];
        let indexes: Vec<String> = shards
            .vindex_list()
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.name)
            .filter(|n| n.starts_with(prefix))
            .collect();
        assert!(
            indexes.is_empty(),
            "indexes of the removed tenant: {indexes:?}"
        );
        assert!(
            shards.router(scoped).is_none(),
            "a router of the removed tenant"
        );
        assert_eq!(
            shards.count_tenant_keys(t).await.unwrap(),
            0,
            "keys of the removed tenant"
        );
        assert_eq!(
            s.backend.in_flight(s.acme),
            0,
            "admitted work of the removed tenant"
        );
        assert_eq!(
            shards.tenant_disk_bytes(t),
            0,
            "the removed tenant's disk charge"
        );
        assert_eq!(
            shards.memory().reserved_bytes(),
            reserved,
            "memory credit not back"
        );
    }

    /// The removal of `acme` against `shards` with the wait `drain`: whether
    /// it reached its wait on admitted work before it answered, then, after
    /// `release`, its answer and the end of every admitted work of the tenant.
    async fn delete_releasing(
        s: &Setup,
        shards: &ShardSet,
        drain: std::time::Duration,
        release: impl FnOnce(),
    ) -> (bool, Frame) {
        let name = [Bytes::from_static(b"acme")];
        let probe = Arc::as_ptr(&s.backend) as *const () as usize;
        let before = crate::failpoint::removal_waits(probe);
        let delete = tenant_delete_within(
            &name,
            shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
            drain,
        );
        tokio::pin!(delete);
        let early = tokio::select! {
            f = &mut delete => Some(f),
            () = until("the removal waits on admitted work", || crate::failpoint::removal_waits(probe) > before) => None,
        };
        let waited = early.is_none();
        release();
        let done = match early {
            Some(f) => f,
            None => delete.await,
        };
        until("the tenant's admitted work ended", || {
            s.backend.in_flight(s.acme) == 0
        })
        .await;
        (waited, done)
    }

    fn delete_again(s: &Setup, shards: &ShardSet) -> impl std::future::Future<Output = Frame> {
        let name = [Bytes::from_static(b"acme")];
        let (shards, admin, backend) = (shards.clone(), s.admin, Arc::clone(&s.backend));
        async move {
            tenant_delete_within(
                &name,
                &shards,
                Caller::signed_in(admin),
                Some(&backend),
                std::time::Duration::from_secs(5),
            )
            .await
        }
    }

    /// A real SET of the tenant, received by its shard and still running
    /// there when its caller goes: the removal waits for it, so the write
    /// does not outlive the erase. The gate stands in for the write's wait on
    /// the group commit, during which the erase's snapshot does not see it.
    #[tokio::test]
    async fn a_write_whose_caller_is_gone_does_not_outlive_the_removal() {
        let s = setup();
        let reserved = s.shards.memory().reserved_bytes();
        let held = gate(P::KvSetHeld, "late");
        {
            let mut state = ConnectionState::new(0);
            let (mut tenant, mut authed) = (s.acme, true);
            let set = Command::Set {
                key: Bytes::from_static(b"late"),
                value: Bytes::from_static(b"v"),
            };
            let write = dispatch_command(
                set,
                &mut state,
                &mut tenant,
                &mut authed,
                &s.shards,
                Some(&s.backend),
                Peer::UNKNOWN,
                None,
            );
            tokio::pin!(write);
            tokio::select! {
                f = &mut write => panic!("the write answered through its gate: {f:?}"),
                () = wait_reached(P::KvSetHeld, "late") => {}
            }
            // The caller goes: its future, and the guard it held, dropped.
        }
        let (waited, done) =
            delete_releasing(&s, &s.shards, std::time::Duration::from_secs(5), || {
                drop(held)
            })
            .await;
        assert!(
            waited,
            "the removal answered with the tenant's write still in its shard"
        );
        assert!(fired_gate_at(P::KvSetHeld, "late"));
        assert!(matches!(&done, Frame::Array(_)), "{done:?}");
        let got = kv_get(&kv(&["late"]), &s.shards, s.acme, None).await;
        assert!(
            !matches!(got, Frame::Bulk(_)),
            "a write of the removed tenant outlived the removal: {got:?}"
        );
        nothing_left(
            &s,
            &s.shards,
            &scope_vindex_or_reject(s.acme, "none").unwrap(),
            reserved,
        )
        .await;
        s.shards.shutdown().await.unwrap();
    }

    /// A reshard of the tenant's index whose caller goes before the job
    /// decides to publish: the removal waits for the job, and nothing of the
    /// tenant is left.
    #[tokio::test]
    async fn a_reshard_whose_caller_is_gone_ends_before_the_removal_answers() {
        let s = setup();
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let reserved = shards.memory().reserved_bytes();
        let scoped = indexed(&shards, s.acme, "pre", 40).await;
        let held = gate(P::PlacementBeforeArbitration, &scoped);
        {
            let mut state = ConnectionState::new(0);
            let (mut tenant, mut authed) = (s.acme, true);
            let cmd = Command::SkegVindexReshard { args: kv(&["pre"]) };
            let reshard = dispatch_command(
                cmd,
                &mut state,
                &mut tenant,
                &mut authed,
                &shards,
                Some(&s.backend),
                Peer::UNKNOWN,
                None,
            );
            tokio::pin!(reshard);
            tokio::select! {
                f = &mut reshard => panic!("the reshard answered through its gate: {f:?}"),
                () = wait_reached(P::PlacementBeforeArbitration, &scoped) => {}
            }
        }
        let (waited, done) =
            delete_releasing(&s, &shards, std::time::Duration::from_secs(5), || {
                drop(held)
            })
            .await;
        assert!(
            waited,
            "the removal answered with the tenant's placement job still running"
        );
        assert!(fired_gate_at(P::PlacementBeforeArbitration, &scoped));
        assert!(matches!(&done, Frame::Array(_)), "{done:?}");
        nothing_left(&s, &shards, &scoped, reserved).await;
        shards.shutdown().await.unwrap();
        s.shards.shutdown().await.unwrap();
    }

    /// The reshard's router published and its moves still to come when the
    /// caller goes: the removal waits; past its limit it answers an error
    /// that does not claim the erase, the data still there; once the job has
    /// ended the same removal again leaves nothing, router included.
    #[tokio::test]
    async fn a_reshard_past_its_publication_whose_caller_is_gone_holds_the_removal() {
        let s = setup();
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let reserved = shards.memory().reserved_bytes();
        let scoped = indexed(&shards, s.acme, "post", 40).await;
        let held = gate(P::ReshardMovesPending, &scoped);
        {
            let mut state = ConnectionState::new(0);
            let (mut tenant, mut authed) = (s.acme, true);
            let cmd = Command::SkegVindexReshard {
                args: kv(&["post"]),
            };
            let reshard = dispatch_command(
                cmd,
                &mut state,
                &mut tenant,
                &mut authed,
                &shards,
                Some(&s.backend),
                Peer::UNKNOWN,
                None,
            );
            tokio::pin!(reshard);
            tokio::select! {
                f = &mut reshard => panic!("the reshard answered through its gate: {f:?}"),
                () = wait_reached(P::ReshardMovesPending, &scoped) => {}
            }
        }
        assert!(
            shards.router(&scoped).is_some(),
            "fixture: the router is published"
        );
        let (waited, first) = {
            let name = [Bytes::from_static(b"acme")];
            let probe = Arc::as_ptr(&s.backend) as *const () as usize;
            let before = crate::failpoint::removal_waits(probe);
            let delete = tenant_delete_within(
                &name,
                &shards,
                Caller::signed_in(s.admin),
                Some(&s.backend),
                std::time::Duration::from_millis(300),
            );
            tokio::pin!(delete);
            let early = tokio::select! {
                f = &mut delete => Some(f),
                () = until("the removal waits on admitted work", || crate::failpoint::removal_waits(probe) > before) => None,
            };
            let waited = early.is_none();
            (
                waited,
                match early {
                    Some(f) => f,
                    None => delete.await,
                },
            )
        };
        assert!(waited, "the removal did not wait on the job");
        assert!(
            matches!(&first, Frame::Error(e) if e.contains("still running") && e.contains("not erased")),
            "{first:?}"
        );
        assert!(
            shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|r| r.name == scoped),
            "the index erased under a job still moving its rows"
        );
        drop(held);
        assert!(fired_gate_at(P::ReshardMovesPending, &scoped));
        until("the job ended", || s.backend.in_flight(s.acme) == 0).await;
        let again = delete_again(&s, &shards).await;
        assert!(matches!(&again, Frame::Array(_)), "{again:?}");
        nothing_left(&s, &shards, &scoped, reserved).await;
        shards.shutdown().await.unwrap();
        s.shards.shutdown().await.unwrap();
    }

    /// A pipelined VSET held in its shard, its caller gone: the removal waits
    /// for the row and leaves nothing of it.
    #[tokio::test]
    async fn a_pipelined_write_whose_caller_is_gone_does_not_outlive_the_removal() {
        let s = setup();
        let reserved = s.shards.memory().reserved_bytes();
        let scoped = indexed(&s.shards, s.acme, "pipe", 0).await;
        let key = format!("{scoped}#7");
        let held = gate(P::VsetHeld, &key);
        {
            let cmd = Command::SkegVset {
                args: vec![
                    Bytes::from_static(b"pipe"),
                    Bytes::from_static(b"7"),
                    row_bytes(7),
                ],
            };
            let write = exec_pipelined(cmd, s.acme, s.shards.clone(), Some(Arc::clone(&s.backend)));
            tokio::pin!(write);
            tokio::select! {
                f = &mut write => panic!("the write answered through its gate: {f:?}"),
                () = wait_reached(P::VsetHeld, &key) => {}
            }
        }
        let (waited, done) =
            delete_releasing(&s, &s.shards, std::time::Duration::from_secs(5), || {
                drop(held)
            })
            .await;
        assert!(
            waited,
            "the removal answered with the tenant's pipelined write still in its shard"
        );
        assert!(fired_gate_at(P::VsetHeld, &key));
        assert!(matches!(&done, Frame::Array(_)), "{done:?}");
        nothing_left(&s, &s.shards, &scoped, reserved).await;
        s.shards.shutdown().await.unwrap();
    }

    /// A VMSET over two shards, one row held in its shard while the rows of
    /// the other shard are committed, its caller gone: the removal waits for
    /// that one shard.
    #[tokio::test]
    async fn a_multi_shard_write_with_one_shard_held_does_not_outlive_the_removal() {
        let s = setup();
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let reserved = shards.memory().reserved_bytes();
        let scoped = indexed(&shards, s.acme, "multi", 0).await;
        let on = |id: u64| crate::shard::shard_for(&id.to_le_bytes(), 2);
        let ids: Vec<u64> = (0..8).collect();
        let held_id = ids[0];
        let other: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|id| on(*id) != on(held_id))
            .collect();
        assert!(!other.is_empty(), "fixture: the rows fall on both shards");
        let key = format!("{scoped}#{held_id}");
        let held = gate(P::VsetHeld, &key);
        {
            let mut args = vec![Bytes::from_static(b"multi")];
            for id in &ids {
                args.extend([Bytes::from(id.to_string()), row_bytes(*id), Bytes::new()]);
            }
            let write = exec_pipelined(
                Command::SkegVmset { args },
                s.acme,
                shards.clone(),
                Some(Arc::clone(&s.backend)),
            );
            tokio::pin!(write);
            tokio::select! {
                f = &mut write => panic!("the write answered through its gate: {f:?}"),
                () = wait_reached(P::VsetHeld, &key) => {}
            }
            // The other shard's rows committed, observed, before the caller goes.
            for id in &other {
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
                while shards.vget(&scoped, *id).await.unwrap().is_none() {
                    assert!(
                        tokio::time::Instant::now() < deadline,
                        "row {id} of the other shard not committed"
                    );
                    tokio::select! {
                        f = &mut write => panic!("the write answered through its gate: {f:?}"),
                        () = tokio::time::sleep(std::time::Duration::from_millis(5)) => {}
                    }
                }
            }
        }
        let (waited, done) =
            delete_releasing(&s, &shards, std::time::Duration::from_secs(5), || {
                drop(held)
            })
            .await;
        assert!(
            waited,
            "the removal answered with one shard still holding the tenant's row"
        );
        assert!(fired_gate_at(P::VsetHeld, &key));
        assert!(matches!(&done, Frame::Array(_)), "{done:?}");
        nothing_left(&s, &shards, &scoped, reserved).await;
        shards.shutdown().await.unwrap();
        s.shards.shutdown().await.unwrap();
    }

    /// A placement job held before it decides to publish while its index is
    /// dropped and made again under the same name: the job refuses to
    /// publish, and the new index keeps its rows and gets no router.
    #[tokio::test]
    async fn an_old_placement_job_does_not_touch_an_index_made_again_under_its_name() {
        let s = setup();
        let dir = tempfile::tempdir().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let t = tenant_u128(s.acme);
        let scoped = indexed(&shards, s.acme, "gen", 40).await;
        let held = gate(P::PlacementBeforeArbitration, &scoped);
        let job = tokio::spawn({
            let (shards, scoped) = (shards.clone(), scoped.clone());
            async move { shards.reshard(&scoped, 0.25, 10, t).await }
        });
        wait_reached(P::PlacementBeforeArbitration, &scoped).await;
        shards.vindex_drop(&scoped, t).await.unwrap();
        shards.vindex_create_scoped(&scoped, 4, 1, 1).await.unwrap();
        for id in 100..103 {
            shards
                .vset(&scoped, id, row(id), t, None, None)
                .await
                .unwrap();
        }
        drop(held);
        let refused = job.await.unwrap();
        assert!(
            matches!(&refused, Err(crate::shard::ShardError::InvalidRequest(m)) if m.contains("dropped or recreated")),
            "{refused:?}"
        );
        assert!(
            shards.router(&scoped).is_none(),
            "the old job published a router into the new index"
        );
        for id in 100..103 {
            assert!(
                shards.vget(&scoped, id).await.unwrap().is_some(),
                "row {id} of the new index"
            );
        }
        assert!(
            shards.vget(&scoped, 0).await.unwrap().is_none(),
            "a row of the old index in the new one"
        );
        shards.shutdown().await.unwrap();
        s.shards.shutdown().await.unwrap();
    }

    /// The identity removed and not durable, its quota row left, then the
    /// wait expiring: the reply keeps the first fact ahead of the second.
    #[tokio::test]
    async fn a_removal_not_durable_then_past_its_wait_says_both() {
        let s = setup();
        s.be.set_limits(
            s.acme,
            crate::quota::TenantLimits {
                max_vectors: Some(1),
                max_disk_bytes: None,
            },
        )
        .unwrap();
        let quotas = format!("{}.quotas", s.auth.display());
        let auth_bytes = std::fs::read(&s.auth).unwrap();
        let held = admitted(&s);
        let f = {
            let _a = failing_at(W::CredentialDirSync, &s.auth.display().to_string());
            let _q = failing_at(W::CredentialRename, &quotas);
            tenant_delete_within(
                &[Bytes::from_static(b"acme")],
                &s.shards,
                Caller::signed_in(s.admin),
                Some(&s.backend),
                std::time::Duration::from_millis(200),
            )
            .await
        };
        assert!(
            matches!(&f, Frame::Error(e) if e.starts_with("NOTDURABLE") && e.contains("quota row left") && e.contains("still running")),
            "{f:?}"
        );
        assert!(!s.be.has_tenant(s.acme), "logins back in memory");
        assert_ne!(
            std::fs::read(&s.auth).unwrap(),
            auth_bytes,
            "auth file not renamed"
        );
        drop(held);
        let again = delete_again(&s, &s.shards).await;
        assert!(matches!(&again, Frame::Array(_)), "{again:?}");
        assert_eq!(s.be.limits(s.acme), crate::quota::TenantLimits::default());
        s.shards.shutdown().await.unwrap();
    }

    /// The same, the erase failing instead: the reply keeps NOTDURABLE; a
    /// durable removal whose erase fails says only the erase.
    #[tokio::test]
    async fn a_removal_whose_erase_fails_keeps_what_the_identity_removal_left() {
        let s = setup();
        let erase = s.shards.erase_key(tenant_u128(s.acme));
        let quotas = format!("{}.quotas", s.auth.display());
        let f = {
            let _a = failing_at(W::CredentialDirSync, &s.auth.display().to_string());
            let _q = failing_at(W::CredentialRename, &quotas);
            let _e = failing_at(W::TenantErase, &erase);
            delete_again(&s, &s.shards).await
        };
        assert!(fired_at(W::TenantErase, &erase));
        assert!(
            matches!(&f, Frame::Error(e) if e.starts_with("NOTDURABLE") && e.contains("erase refused")),
            "{f:?}"
        );
        let control = {
            let _e = failing_at(W::TenantErase, &erase);
            delete_again(&s, &s.shards).await
        };
        assert!(
            matches!(&control, Frame::Error(e) if !e.contains("NOTDURABLE") && e.contains("erase refused")),
            "{control:?}"
        );
        let again = delete_again(&s, &s.shards).await;
        assert!(matches!(&again, Frame::Array(_)), "{again:?}");
        s.shards.shutdown().await.unwrap();
    }

    /// The caller's own tenant: its own command would wait on itself.
    #[tokio::test]
    async fn an_admin_cannot_delete_its_own_tenant() {
        let s = setup();
        let f = skeg_tenant_delete(
            &[Bytes::from_static(b"admin")],
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
        )
        .await;
        assert!(
            matches!(&f, Frame::Error(e) if e.contains("own tenant")),
            "{f:?}"
        );
        assert!(s.be.has_tenant(s.admin));
        s.shards.shutdown().await.unwrap();
    }

    /// The composed failure through the dispatcher: the reply says the
    /// removal is not durable and the row is left, and the erase still ran.
    #[tokio::test]
    async fn tenant_delete_reports_a_removal_not_durable_with_its_row_left() {
        let s = setup();
        s.be.set_limits(
            s.acme,
            crate::quota::TenantLimits {
                max_vectors: Some(1),
                max_disk_bytes: None,
            },
        )
        .unwrap();
        let quotas = format!("{}.quotas", s.auth.display());
        let auth = s.auth.display().to_string();
        arm_at(W::CredentialDirSync, &auth);
        arm_at(W::CredentialRename, &quotas);
        let f = skeg_tenant_delete(
            &[Bytes::from_static(b"acme")],
            &s.shards,
            Caller::signed_in(s.admin),
            Some(&s.backend),
        )
        .await;
        disarm_at(W::CredentialDirSync, &auth);
        disarm_at(W::CredentialRename, &quotas);
        assert!(fired_at(W::CredentialDirSync, &auth) && fired_at(W::CredentialRename, &quotas));
        assert!(
            matches!(&f, Frame::Error(e) if e.starts_with("NOTDURABLE") && e.contains("quota row left") && e.contains("data is erased")),
            "{f:?}"
        );
        s.shards.shutdown().await.unwrap();
    }

    /// What a client reads for each way a write can stop short.
    #[test]
    fn a_write_applied_and_not_durable_never_reads_as_nothing_changed() {
        use crate::tenant::QuotaAdminError as E;
        assert_eq!(
            quota_error(&E::Unsupported, "setting quotas"),
            "ERR backend does not support setting quotas"
        );
        assert!(
            quota_error(&E::NotSaved("x".into()), "setting quotas").contains("nothing changed")
        );
        let not_durable = quota_error(&E::NotDurable("x".into()), "setting quotas");
        assert!(
            not_durable.starts_with("NOTDURABLE ") && !not_durable.contains("nothing changed"),
            "{not_durable}"
        );
    }
}
