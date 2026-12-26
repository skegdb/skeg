// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Native protocol connection handler: reads frames, dispatches them to the
//! shard set and maps the results to responses.

use bytes::Bytes;
use bytes::BytesMut;
use skeg_proto::{
    ErrCode, Flags, Frame, FrameParser, NativeCapabilities, NativeVectorKindV2, VERSION_V1,
    VERSION_V2, decode_key_payload, decode_mget_payload, decode_set_payload,
    decode_vindex_create_payload, decode_vname_id_payload, decode_vname_payload,
    decode_vsearch_payload, decode_vset_payload, encode_err, encode_ok, encode_ok_bool,
    encode_ok_mget, encode_ok_native_capabilities, encode_ok_shards, encode_ok_stats,
    encode_ok_value, encode_ok_vindex_list, encode_ok_vsearch, f32_vec_to_bytes,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tracing::{Instrument, debug, warn};

use skeg_core::Durability;

use std::sync::Arc;

use crate::ingress::ConnectionBudget;
use crate::shard::{Persistence, ShardError, ShardSet};

/// Durability applied to writes that do not request one explicitly.
/// `Kernel` survives a process crash and kernel panic without paying the
/// `F_FULLFSYNC` cost on every write - the right default for AI workloads
/// (see `design-write-perf.md`).
const DEFAULT_DURABILITY: Durability = Durability::Kernel;

/// Per-connection driver for the binary protocol.
///
/// `budget` is this connection's share of the ingress class, taken at accept
/// and held for the whole life of the connection - the same class the RESP3
/// listener draws on, so a native peer and a Redis client compete for one
/// total instead of the native one being invisible. `fp_key` is the listener's
/// port, which is what an ingress failpoint is keyed on.
pub async fn handle_connection(
    mut stream: TcpStream,
    shards: ShardSet,
    budget: ConnectionBudget,
    fp_key: Arc<str>,
    admin_channel: crate::AdminChannel,
) {
    let mut budget = crate::ingress::HeldForWork::new(budget);
    let peer = stream.peer_addr().ok();
    debug!(?peer, "connection accepted");
    // The native wire has no backend: the operator is the local channel's,
    // decided once from the socket accepted.
    let operator = crate::admin_channel::local_operator(admin_channel, peer.map(|p| p.ip()));

    // The parser refuses a declared payload_len larger than this connection
    // will ever be allowed to hold, ON THE HEADER. Without it the 24 bytes
    // that declare a length are free and the buffering that follows is not.
    let mut parser = FrameParser::with_limit(native_frame_limit(budget.allowance()));
    // The floor, not an eager 64 KiB. A connection that says nothing must not
    // pin real memory for existing; the buffer grows below, under the budget,
    // once there is something to read.
    let mut buf = BytesMut::with_capacity(4096);
    // At shutdown the request being served is answered and nothing new is
    // started: the wait for the next frame ends and the connection closes.
    let mut closing = crate::auth_admission::server_closing();

    loop {
        if crate::auth_admission::closed(closing.as_ref()) {
            break;
        }
        #[cfg(any(test, feature = "failpoints"))]
        let fed_from = (buf.capacity(), parser.buffered_capacity());
        let fed = parser.feed(&mut buf);
        #[cfg(any(test, feature = "failpoints"))]
        {
            // The payload buffer as the feed left it; a frame it completed
            // took its buffer, grown at most to the declared length.
            let after = match &fed {
                Ok(Some(frame)) => fed_from.1.max(frame.payload.len()),
                _ => parser.buffered_capacity(),
            };
            if after > 0 {
                crate::failpoint::native_feed(
                    &fp_key,
                    fed_from.0,
                    fed_from.1,
                    after,
                    budget.held_bytes(),
                );
            }
        }
        match fed {
            Ok(Some(frame)) => {
                // RESERVE BEFORE COMMIT for a mutation: `dispatch` builds
                // its reply and, for these ops, commits the write in the
                // same call, so the only way to reserve before the commit
                // is before `dispatch` runs at all. A refusal here means
                // `dispatch` is never called, so nothing it would have done
                // is later refused.
                let precommit_refusal = match native_reply_upper_bound(frame.header.op) {
                    Some(bound) if bound > 0 => {
                        let want = buf.capacity().saturating_add(bound);
                        budget.grow_to(want).err()
                    }
                    _ => None,
                };
                let dispatched = if let Some(e) = precommit_refusal {
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedGrowth);
                    let admission = crate::admission::AdmissionError::from(e);
                    Some(encode_err(
                        frame.header.req_id,
                        admission.code(),
                        &admission.to_string(),
                    ))
                } else {
                    // The read preflight's side of the connection: what this
                    // socket already holds, and the budget a KV read's own
                    // reply has to be granted BEFORE the values are fetched.
                    // Same figure the reply charge below uses, so a read that
                    // was admitted here is not charged twice.
                    let held = buf.capacity().max(frame.payload.len());
                    let work = budget.token();
                    dispatch(
                        &frame,
                        &shards,
                        &mut crate::resp3_handler::ReadAdmission::new(&mut budget, held)
                            .with_reply_cap(NATIVE_REPLY_CAP)
                            .with_work(work),
                        operator,
                    )
                    .await
                };
                if let Some(response) =
                    dispatched.map(|response| response_for_version(response, frame.header.version))
                {
                    // The reply side of the same connection, charged the same
                    // way. It is not retained here - the encoders build a fresh
                    // buffer per response and it is dropped after the write, so
                    // there is nothing to trim - but while it exists it is this
                    // socket's memory, and a `VSEARCH` with payloads or a wide
                    // `MGET` is not small. Counted rather than refused: the
                    // work behind the answer has already committed.
                    let held = buf.capacity().max(frame.payload.len());
                    if budget.grow_to(held.saturating_add(response.len())).is_err() {
                        skeg_telemetry::tick_counter(
                            skeg_telemetry::Counter::IngressReplyOverBudget,
                        );
                    }
                    let sent = stream.write_all(&response).await;
                    drop(response);
                    budget.shrink_to(held);
                    if sent.is_err() {
                        break;
                    }
                }
            }
            Ok(None) => {
                // Same order as the RESP3 loop, and the same reasons: give back
                // what a drained buffer released, work out the capacity
                // `reserve` is about to leave behind, charge for THAT, and only
                // then let the buffer get there.
                // A payload in flight is held by the parser, not by `buf`:
                // charged for its declared length, doubling included, for as
                // long as the frame is incomplete.
                crate::resp3_handler::trim_idle(&mut buf);
                let in_flight = parser.payload_bound();
                budget.shrink_to(native_held_for(buf.capacity(), in_flight));
                let ceiling = native_read_ceiling(budget.allowance(), in_flight);
                let to = crate::resp3_handler::read_capacity(buf.len(), buf.capacity(), ceiling);
                let want = native_held_for(to, in_flight);
                if let Err(e) = crate::ingress::grow_or_stall(&mut budget, want, &fp_key).await {
                    drop(std::mem::take(&mut buf));
                    budget.shrink_to(4096);
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::IngressRefusedGrowth);
                    warn!(?peer, "ingress refused: {e}");
                    // req_id 0: the frame that would have carried one has not
                    // been parsed, and inventing an id would make a client
                    // match this to something it sent. The code is derived
                    // from the same classification the RESP3 line uses, so a
                    // client that retries on one wire retries on the other.
                    let admission = crate::admission::AdmissionError::from(e);
                    let body = encode_err(0, admission.code(), &admission.to_string());
                    let _ = stream.write_all(&body).await;
                    break;
                }
                crate::resp3_handler::grow_for_read(&mut buf, to);
                let read = tokio::select! {
                    read = stream.read_buf(&mut buf) => read,
                    () = crate::auth_admission::until_closed(&mut closing) => break,
                };
                match read {
                    Ok(0) => break,
                    Ok(_) => {
                        if let Err(e) = budget.grow_to(native_held_for(buf.capacity(), in_flight)) {
                            drop(std::mem::take(&mut buf));
                            budget.shrink_to(4096);
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::IngressRefusedGrowth,
                            );
                            warn!(?peer, "ingress refused after read: {e}");
                            let admission = crate::admission::AdmissionError::from(e);
                            let body = encode_err(0, admission.code(), &admission.to_string());
                            let _ = stream.write_all(&body).await;
                            break;
                        }
                    }
                    Err(e) => {
                        warn!(?peer, "read error: {e}");
                        break;
                    }
                }
            }
            Err(e) => {
                warn!(?peer, "protocol error: {e}");
                // A frame larger than this connection may ever hold is
                // REFUSED, not ignored. The parser catches it on the 24 bytes
                // that declared the length - which is the only place the
                // refusal is free - and the connection then closed without a
                // word, which a client reads as a network fault and answers
                // with a reconnect and the same frame. Saying so by name
                // costs one frame and turns an infinite loop into an error
                // the caller can act on.
                //
                // Only this one. The other parse errors mean the peer is not
                // speaking this protocol at all, and a reply to a stream that
                // is already desynced is a guess about where it restarts.
                //
                // req_id 0: the header that would have carried one did not
                // parse, and inventing an id would make a client match this
                // to something it sent.
                if let skeg_proto::ParseError::FrameTooLarge { len, max } = e {
                    let refusal = crate::admission::AdmissionError::RequestTooLarge {
                        what: "native frame payload bytes",
                        limit: u64::from(max),
                        got: u64::from(len),
                    };
                    let body = encode_err(0, refusal.code(), &refusal.to_string());
                    let _ = stream.write_all(&body).await;
                }
                break;
            }
        }
    }

    if crate::fp_ingress!(
        crate::failpoint::IngressFailpoint::ReleaseDeferredOnClose,
        &fp_key
    ) {
        tokio::task::yield_now().await;
    }
    drop(budget);
    debug!(?peer, "connection closed");
}

/// Responses must stay in the request's native protocol version. The typed
/// response encoders intentionally default to v1 for legacy callers, so this
/// is the sole server-side point that applies the connection's frame version.
fn response_for_version(response: Bytes, version: u8) -> Bytes {
    if version == VERSION_V1 {
        return response;
    }
    // Reuses the buffer only when this is its sole holder, and copies otherwise.
    let mut response = BytesMut::from(response);
    response[2] = version;
    response.freeze()
}

/// The same backend/persistence contract RESP3 states, on the native wire.
///
/// Both properties come off the payload as bytes, and the refusals are the
/// same ones for the same reasons: a flat index is never durable, an
/// ephemeral disk index is not offered, and an unknown byte is
/// refused rather than read as the nearest known value. The one default this
/// path allows is v1's own historical meaning; every other pairing has to be
/// spelled by a version that can carry it.
fn native_persistence(
    version: u8,
    backend: u8,
    persistence: Option<u8>,
) -> Result<Persistence, &'static str> {
    // v1 carried four fields and could negotiate nothing beyond them, so
    // the one pairing it can mean is the one it always meant: disk,
    // durable. A v1 caller reaching for anything else is told which
    // version has it, rather than being handed a durability it had no way
    // to ask for - in either direction.
    let Some(persistence) = persistence else {
        return match backend {
            1 => Ok(Persistence::Durable),
            _ => Err("native v1 creates disk indexes only; use native v2 for BACKEND flat"),
        };
    };
    if version == VERSION_V1 {
        return Err("vindex persistence needs native v2");
    }
    let Some(persistence) = Persistence::from_wire(persistence) else {
        return Err("vindex persistence must be 0 (ephemeral) or 1 (durable)");
    };
    match (backend, persistence) {
        (1, Persistence::Durable) => Ok(Persistence::Durable),
        (1, Persistence::Ephemeral) => {
            Err("an ephemeral disk index is not offered: a disk index is its files")
        }
        (0, Persistence::Ephemeral) => Ok(Persistence::Ephemeral),
        (0, Persistence::Durable) => {
            Err("a durable flat index is not offered: a flat index is ephemeral")
        }
        _ => Err("vindex backend must be 0 (flat) or 1 (disk)"),
    }
}

/// Validate the raw `VINDEX.CREATE` kind byte against the frame version.
///
/// Native v1 is deliberately limited to its original three kinds. Its code 3
/// meant PQ in released Python clients, so accepting it as today's TQ1 would
/// silently create a different index than the caller requested.
fn native_vindex_kind_is_allowed(version: u8, kind: u8) -> Result<(), &'static str> {
    match version {
        VERSION_V1 => match kind {
            0..=2 => Ok(()),
            3 => Err("native v1 kind 3 is PQ; use RESP3 or native v2"),
            _ => Err("native v1 supports only f32, int8, and binary"),
        },
        VERSION_V2 => NativeVectorKindV2::try_from(kind)
            .map(|_| ())
            .map_err(|_| "native v2 kind must be f32, int8, binary, tq1, tq2, or tq4"),
        _ => Err("unsupported native protocol version"),
    }
}

/// The native error frame for a shard error.
///
/// Mapping these to [`ErrCode::Internal`] would tell a client to give up,
/// including on the refusals that are momentary, and a `BACKPRESSURE` word
/// written into a message would arrive as prose at byte 16 of a string a
/// client is not supposed to parse. So the classification is a byte, and it
/// comes from the same function the RESP3 code word comes from.
///
/// Exhaustive: a variant added to `ShardError` does not compile until
/// somebody says which code it carries.
fn shard_err_to_response(req_id: u64, e: &ShardError) -> Bytes {
    // Level per arm, same rule as the RESP3 handler's `shard_error`: a
    // refusal the caller caused is sampled, a fault the server had is not.
    // Both wires share one implementation of that decision for the same
    // reason they share one classification.
    let (code, message) = match e {
        // The message WITHOUT the code word: the byte carries it here, and
        // repeating it in the text is how a client ends up parsing both.
        ShardError::Admission(a) => {
            crate::admission::log_refusal(a);
            (a.code(), a.to_string())
        }
        // Only a conversion's store refuses so, and none is served; as the
        // memory refusal it is.
        ShardError::ConvertedFlush(m) => {
            let a = crate::admission::AdmissionError::MemoryAtWrite(*m);
            crate::admission::log_refusal(&a);
            (a.code(), a.to_string())
        }
        // Same mapping as the RESP3 handler's, to the same classification:
        // a full pool is momentary, and the code says so.
        ShardError::Busy => {
            let busy = crate::admission::AdmissionError::Busy;
            crate::admission::log_refusal(&busy);
            (busy.code(), busy.to_string())
        }
        // Not reached from this listener (no whole-row read on the native
        // wire); answered as `Busy` is, with its own reason.
        ShardError::RowKeptChanging { .. } => {
            (crate::admission::AdmissionError::Busy.code(), e.to_string())
        }
        ShardError::InvalidRequest(msg) => {
            crate::admission::debug_assert_not_a_smuggled_refusal(msg);
            crate::admission::log_invalid_request(msg);
            (ErrCode::InvalidRequest, msg.clone())
        }
        // A name that exists is the caller's mistake, not the server's
        // fault: the same class as an invalid request.
        // The native wire names are raw (it is always tenant zero), so the
        // shard's name is the public one; the remedies are the native ops:
        // VindexList exists, VindexInfo does not, so the dimension error
        // names none.
        ShardError::AlreadyExists(_) | ShardError::DimMismatch { .. } => {
            let msg = e.to_string();
            crate::admission::log_invalid_request(&msg);
            (ErrCode::InvalidRequest, msg)
        }
        ShardError::NotFound { .. } => {
            let msg = format!("{e}; VindexList lists the indexes");
            crate::admission::log_invalid_request(&msg);
            (ErrCode::NotFound, msg)
        }
        ShardError::IndexUnreadable { .. }
        | ShardError::IndexStateUnknown { .. }
        | ShardError::IndexIncomplete { .. }
        | ShardError::ShardsDisagree { .. }
        | ShardError::IndexInconsistent { .. }
        | ShardError::IndexPredatesGenerations { .. }
        | ShardError::IndexNeedsConversion { .. } => {
            warn!("shard error: {e}");
            (ErrCode::Internal, e.to_string())
        }
        ShardError::Unavailable => {
            warn!("shard error: {e}");
            (ErrCode::Internal, e.to_string())
        }
        ShardError::Storage(msg) => {
            crate::admission::debug_assert_not_a_smuggled_refusal(msg);
            warn!("shard error: {e}");
            (ErrCode::Internal, e.to_string())
        }
    };
    encode_err(req_id, code, &message)
}

/// A read refusal as a native `Err` frame.
///
/// The twin of the RESP3 renderer, over the SAME `ReadRefusal` value: the
/// classification is decided once, in the preflight, and each wire only
/// chooses how to spell it. That is what stops a client getting a weaker
/// answer by picking a protocol.
/// The most VALUE bytes a native `GET`/`MGET` reply may carry: one frame,
/// less the room its own framing needs. A reply past `MAX_FRAME_SIZE` would
/// be measured, reserved, fetched and then refused by every conforming
/// client's parser; the preflight refuses it by name instead, before the
/// store is touched. The margin covers the header and one length prefix per
/// value at `MAX_MGET_KEYS`.
const NATIVE_REPLY_CAP: usize =
    skeg_proto::MAX_FRAME_SIZE as usize - 64 - 8 * crate::resp3_handler::MAX_MGET_KEYS;

fn read_refusal_response(req_id: u64, refusal: &crate::resp3_handler::ReadRefusal) -> Bytes {
    match refusal {
        crate::resp3_handler::ReadRefusal::Admission(a) => {
            encode_err(req_id, a.code(), &a.to_string())
        }
        crate::resp3_handler::ReadRefusal::Shard(e) => shard_err_to_response(req_id, e),
    }
}

/// The index name of a native request: UTF-8, and free of the tenant-scope
/// separator.
///
/// EVERY arm that takes an index name goes through this, and that is the whole
/// point of it existing. The native protocol has no tenant: it calls with
/// tenant `0` and the client's raw name. Closing the create door stops a
/// client MAKING a key that reads as another tenant's, but not one NAMING a
/// key that already exists - a tenant's index, created over RESP3 from an id
/// the server authenticated, is just a string here. Without this, VGET reads
/// that tenant's vectors, VSET writes into its index, and VDEL and
/// VINDEX.DROP destroy them, from a connection that authenticated as nobody.
///
/// Returns the encoded error frame to send back, so a new arm that forgets the
/// check is a name it cannot use rather than a hole it cannot see.
fn native_index_name(req_id: u64, raw: &Bytes) -> Result<&str, Bytes> {
    let Ok(name) = std::str::from_utf8(raw) else {
        return Err(encode_err(
            req_id,
            ErrCode::InvalidRequest,
            "index name not utf-8",
        ));
    };
    if let Err(e) = crate::shard::reject_scope_separator(name) {
        return Err(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string()));
    }
    Ok(name)
}

/// Whether `op`'s reply is knowable, and bounded, from the request alone -
/// before `dispatch` runs and, for a mutation, before it commits.
///
/// The six ops that mutate (`Set`, `Del`, `Vset`, `Vdel`, `VindexCreate`,
/// `VindexDrop`) answer with a small, fixed-shape frame - `OK` or a bounded
/// error line - regardless of the request's own size, so a constant bound
/// covers every one of them; reserving it BEFORE `dispatch` is called is
/// what makes the reservation precede the commit `dispatch` performs inline
/// with building that reply.
///
/// `None` covers everything else. None of it commits anything on the way to
/// answering, so there is no commit for a pre-dispatch refusal to protect -
/// which matters, because adding one anyway is not free: a SEPARATE
/// reservation on top of what a connection already holds can push it a few
/// bytes past a floor it was already sitting at, and a class that is
/// genuinely full then refuses a request that would have cost nothing.
/// `Ping`/`NativeHello` are exactly that shape (fixed, tiny, already
/// covered), and the reads (`Get`, `Mget`, `Vget`, `Vsearch`, `Stats`,
/// `Shards`, `VindexList`) are sized by the store, not the request - their
/// reservation stays where it already was, charged against
/// `response.len()` once `dispatch` has built it, because `dispatch` builds
/// each read's reply with a direct call to an `encode_*` function inside
/// its own match arm rather than through an intermediate value this caller
/// can measure first; unlike the RESP3 wire's `Frame`, there is no shared
/// pre-encode representation to size here without threading one through
/// every read arm, which is a larger change than this bound needs. An op
/// this dispatcher does not implement (or one a future proto version added
/// that this build does not know - `skeg_proto::Op` is
/// `#[non_exhaustive]`) falls through to the same short "not implemented"
/// frame and needs nothing new either.
fn native_reply_upper_bound(op: skeg_proto::Op) -> Option<usize> {
    use skeg_proto::Op;
    match op {
        Op::Set | Op::Del | Op::Vset | Op::Vdel | Op::VindexCreate | Op::VindexDrop => Some(512),
        // The one read whose worst case IS knowable from the request: a
        // vector, and the ceiling on one is a constant
        // (`MAX_VGET_VECTOR_BYTES`). RESP3 reserves the same bound; this wire
        // answers with the same bytes, so protocol choice cannot weaken
        // admission.
        Op::Vget => Some(crate::resp3_handler::vget_reply_upper_bound()),
        _ => None,
    }
}

/// Dispatch a parsed frame to the shard set and return an optional response.
#[allow(clippy::too_many_lines)] // one arm per protocol op; splitting hurts readability
async fn dispatch(
    frame: &Frame,
    shards: &ShardSet,
    read_admission: &mut crate::resp3_handler::ReadAdmission<'_>,
    operator: bool,
) -> Option<Bytes> {
    let req_id = frame.header.req_id;
    let payload = &frame.payload;

    // Flags the operation does not implement are refused before its payload
    // is decoded or any shard is called - NO_REPLY among them, answered with
    // the refusal: there is no reply to suppress for a flag nothing honours.
    let raw = frame.header.flags.bits();
    let allowed = crate::native_flags::allowed_flags_for(frame.header.op as u8);
    if !crate::native_flags::accepted_flags(raw, skeg_proto::Flags::all().bits(), allowed) {
        return Some(encode_err(
            req_id,
            ErrCode::InvalidRequest,
            &format!(
                "flags {raw:#x} are not supported by this operation (supported: {allowed:#x})"
            ),
        ));
    }

    match frame.header.op {
        skeg_proto::Op::Ping => Some(encode_ok(req_id)),

        // Store-wide figures are the operator's.
        skeg_proto::Op::Stats | skeg_proto::Op::Shards if !operator => Some(encode_err(
            req_id,
            ErrCode::InvalidRequest,
            "admin privileges required: the store-wide figures are the operator's (--admin-channel loopback)",
        )),

        skeg_proto::Op::Stats => match shards.stats().await {
            Ok(stats) => Some(encode_ok_stats(req_id, stats)),
            Err(e) => Some(shard_err_to_response(req_id, &e)),
        },

        skeg_proto::Op::Shards => match shards.stats_per_shard().await {
            Ok(rows) => Some(encode_ok_shards(req_id, &rows)),
            Err(e) => Some(shard_err_to_response(req_id, &e)),
        },

        skeg_proto::Op::VindexList => match shards.vindex_list().await {
            Ok(rows) => {
                // Hide every tenant-scoped name, the same rule RESP3 applies
                // to an anonymous connection (`skeg_vindex_list`). This
                // listener has no tenant - it is always tenant 0 - so the
                // names it may see are exactly the unscoped ones. Without
                // this it handed out the scoped name, dim, kind and vector
                // count of every index of every tenant, and a scoped name is
                // the tenant id in hex, so the listing enumerated the tenants
                // as well.
                //
                // Filtered BEFORE the v1 tier check below: that check refuses
                // the call because the ROWS CANNOT BE REPRESENTED to this
                // client, so it must weigh the rows this client receives, not
                // ones it is not allowed to know exist.
                let rows: Vec<_> = rows
                    .into_iter()
                    .filter(|row| !row.name.contains(crate::shard::SCOPE_SEP))
                    .collect();
                if frame.header.version == VERSION_V1 && rows.iter().any(|row| row.kind > 2) {
                    return Some(encode_err(
                        req_id,
                        ErrCode::InvalidRequest,
                        "native v1 cannot represent TurboQuant indexes; use RESP3 or native v2",
                    ));
                }
                // The binary proto's VindexInfo predates the LSM-debt fields;
                // it keeps its wire shape and drops them.
                let info: Vec<skeg_proto::VindexInfo> = rows
                    .into_iter()
                    .map(|row| skeg_proto::VindexInfo {
                        name: row.name,
                        dim: row.dim,
                        kind: row.kind,
                        backend: row.backend,
                        n_vectors: row.n_vectors,
                    })
                    .collect();
                Some(encode_ok_vindex_list(req_id, &info))
            }
            Err(e) => Some(shard_err_to_response(req_id, &e)),
        },

        // Through the same preflight the RESP3 wire runs: the value's length
        // comes from the index, the reply is reserved for it, and only then
        // is the value read. `TenantId::ZERO` because this listener has no
        // tenant: its keys are the anonymous subject's.
        skeg_proto::Op::Get => match decode_key_payload(payload) {
            Ok(key) => match crate::resp3_handler::fetch_within_budget(
                std::slice::from_ref(&key),
                shards,
                crate::tenant::TenantId::ZERO,
                Some(read_admission),
            )
            .await
            {
                Ok(mut values) => match values.pop().flatten() {
                    Some(val) => Some(encode_ok_value(req_id, &val)),
                    None => Some(encode_err(req_id, ErrCode::NotFound, "key not found")),
                },
                Err(refusal) => Some(read_refusal_response(req_id, &refusal)),
            },
            Err(e) => Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
        },

        skeg_proto::Op::Set => match decode_set_payload(payload) {
            // The anonymous subject's key: owner zero, as GET reads it.
            Ok((key, val)) => match shards
                .set(
                    &skeg_core::keyspace::stored(0, &key),
                    &val,
                    DEFAULT_DURABILITY,
                )
                .await
            {
                Ok(()) => {
                    if frame.header.flags.contains(Flags::NO_REPLY) {
                        None
                    } else {
                        Some(encode_ok(req_id))
                    }
                }
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            },
            Err(e) => Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
        },

        skeg_proto::Op::Del => match decode_key_payload(payload) {
            Ok(key) => match shards
                .del(&skeg_core::keyspace::stored(0, &key), DEFAULT_DURABILITY)
                .await
            {
                Ok(existed) => Some(encode_ok_bool(req_id, existed)),
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            },
            Err(e) => Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
        },

        skeg_proto::Op::Mget => match decode_mget_payload(payload) {
            Ok(keys) => match crate::resp3_handler::fetch_within_budget(
                &keys,
                shards,
                crate::tenant::TenantId::ZERO,
                Some(read_admission),
            )
            .await
            {
                Ok(results) => Some(encode_ok_mget(req_id, &results)),
                Err(refusal) => Some(read_refusal_response(req_id, &refusal)),
            },
            Err(e) => Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
        },

        skeg_proto::Op::VindexCreate => {
            let (name, dim, kind, backend, persistence) =
                match decode_vindex_create_payload(payload, frame.header.version) {
                    Ok(v) => v,
                    Err(e) => {
                        return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string()));
                    }
                };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            if let Err(message) = native_vindex_kind_is_allowed(frame.header.version, kind) {
                return Some(encode_err(req_id, ErrCode::InvalidRequest, message));
            }
            let persistence = match native_persistence(frame.header.version, backend, persistence) {
                Ok(p) => p,
                Err(message) => {
                    return Some(encode_err(req_id, ErrCode::InvalidRequest, message));
                }
            };
            match shards
                .vindex_create_with_persistence(name, dim, kind, backend, persistence)
                .await
            {
                Ok(()) => Some(encode_ok(req_id)),
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::VindexDrop => {
            let name = match decode_vname_payload(payload) {
                Ok(v) => v,
                Err(e) => return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
            };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            match shards.vindex_drop(name, 0).await {
                Ok(()) => Some(encode_ok(req_id)),
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::Vset => {
            let (name, id, vector) = match decode_vset_payload(payload) {
                Ok(v) => v,
                Err(e) => return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
            };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            match shards.vset(name, id, vector, 0, None, None).await {
                Ok(()) => {
                    if frame.header.flags.contains(Flags::NO_REPLY) {
                        None
                    } else {
                        Some(encode_ok(req_id))
                    }
                }
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::Vget => {
            let (name, id) = match decode_vname_id_payload(payload) {
                Ok(v) => v,
                Err(e) => return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
            };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            // Its reply was reserved before dispatch: the shard request
            // carries the connection's hold, as a KV read's do.
            let vget = shards.vget(name, id);
            let got = match read_admission.work() {
                Some(hold) => crate::shard::holding(hold, vget).await,
                None => vget.await,
            };
            match got {
                Ok(Some(v)) => Some(encode_ok_value(req_id, &f32_vec_to_bytes(&v))),
                Ok(None) => Some(encode_err(req_id, ErrCode::NotFound, "vector not found")),
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::Vdel => {
            let (name, id) = match decode_vname_id_payload(payload) {
                Ok(v) => v,
                Err(e) => return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
            };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            match shards.vdel(name, id, 0).await {
                Ok(existed) => Some(encode_ok_bool(req_id, existed)),
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::Vsearch => {
            let (name, k, query, l_search) = match decode_vsearch_payload(payload) {
                Ok(v) => v,
                Err(e) => return Some(encode_err(req_id, ErrCode::InvalidRequest, &e.to_string())),
            };
            let name = match native_index_name(req_id, &name) {
                Ok(n) => n,
                Err(frame) => return Some(frame),
            };
            let span = tracing::info_span!(
                "vsearch",
                protocol = "binary",
                vindex = name,
                k,
                l_search,
                vector_dim = query.len(),
                hits = tracing::field::Empty,
            );
            // The native wire is payload-less: drop the (always-None) blob and
            // encode (id, score) pairs. The span is entered on each poll only:
            // a guard held across the await would stay entered on this thread.
            match shards
                .vsearch(name, query, k as usize, l_search, 0, false, None)
                .instrument(span.clone())
                .await
            {
                Ok(hits) => {
                    span.record("hits", hits.len());
                    let pairs: Vec<(u64, f32)> =
                        hits.into_iter().map(|(id, score, _)| (id, score)).collect();
                    Some(encode_ok_vsearch(req_id, &pairs))
                }
                Err(e) => Some(shard_err_to_response(req_id, &e)),
            }
        }

        skeg_proto::Op::NativeHello => {
            if frame.header.version != VERSION_V2 {
                Some(encode_err(
                    req_id,
                    ErrCode::InvalidRequest,
                    "native hello requires protocol version 2",
                ))
            } else if !payload.is_empty() {
                Some(encode_err(
                    req_id,
                    ErrCode::InvalidRequest,
                    "native hello payload must be empty",
                ))
            } else {
                Some(encode_ok_native_capabilities(
                    req_id,
                    NativeCapabilities {
                        protocol_version: VERSION_V2,
                        vector_kind_mask: 0b0011_1111,
                    },
                ))
            }
        }

        op => Some(encode_err(
            req_id,
            ErrCode::InvalidRequest,
            &format!("op {op:?} not implemented"),
        )),
    }
}

/// The largest payload a native frame may declare on a connection allowed
/// `allowance` bytes: the payload's two copies while it doubles, plus the
/// smallest read buffer, fit the allowance.
fn native_frame_limit(allowance: u64) -> u32 {
    let room = crate::resp3_handler::read_reserve(0) as u64;
    let usable = crate::ingress::chargeable(allowance);
    u32::try_from((usable / crate::ingress::PARSE_FACTOR).saturating_sub(room)).unwrap_or(u32::MAX)
}

/// The most the read buffer may grow to with `in_flight` payload bytes
/// declared, on a connection allowed `allowance` bytes.
fn native_read_ceiling(allowance: u64, in_flight: usize) -> usize {
    let usable = usize::try_from(crate::ingress::chargeable(allowance)).unwrap_or(usize::MAX);
    if in_flight == 0 {
        usable / crate::ingress::PARSE_FACTOR as usize
    } else {
        usable.saturating_sub(2 * in_flight)
    }
}

/// What the native loop charges for, as `grow_to` takes it, a read buffer of
/// `input` bytes and a payload of `in_flight` declared bytes in the parser.
///
/// `grow_to(x)` charges `2x`: a buffer and what is parsed out of it. With a
/// payload in flight the parser's buffer may be doubling, its old and new
/// allocation together under `2 * in_flight`, beside the read buffer whose
/// bytes are being copied into it, counted once.
fn native_held_for(input: usize, in_flight: usize) -> usize {
    if in_flight == 0 {
        input
    } else {
        input.max(in_flight + input.div_ceil(2))
    }
}

#[cfg(test)]
mod tests {
    /// While the parser's payload buffer doubles, the old and the new one
    /// live side by side with the read buffer whose bytes are being copied:
    /// the charge covers all three, before the copy.
    #[test]
    fn a_native_payload_s_regrowth_is_charged_before_it_happens() {
        use crate::ingress::charge_for;
        // Declared 4095, arriving 2048 then 2047: 2048 held, 4095 allocated
        // beside them, the second block still in a 4096-byte read buffer.
        assert!(charge_for(native_held_for(4096, 4095)) >= (4096 + 2048 + 4095) as u64);
        for bound in [1usize, 4095, 4096, 100_000, 1 << 20] {
            for input in [0usize, 4096, 8192, 300_000] {
                let peak = input + 2 * bound - 1;
                assert!(
                    charge_for(native_held_for(input, bound)) >= peak as u64,
                    "input {input}, bound {bound}"
                );
            }
        }
    }

    /// The largest frame a connection admits still leaves the read buffer room
    /// to read into, within the allowance.
    #[test]
    fn the_largest_native_frame_fits_its_allowance_with_room_to_read() {
        for allowance in [1u64 << 20, 2 << 20, 5_636_096, 130 << 20] {
            let limit = native_frame_limit(allowance) as usize;
            let ceiling = native_read_ceiling(allowance, limit);
            assert!(
                ceiling >= crate::resp3_handler::read_reserve(0),
                "allowance {allowance}: no room to read"
            );
            let held = crate::ingress::charge_for(native_held_for(ceiling, limit));
            assert!(
                held <= allowance,
                "allowance {allowance}: {held} charged at the largest frame"
            );
        }
    }

    use super::*;
    use skeg_proto::{VERSION_V1, VERSION_V2};

    /// A response nobody else holds takes its version byte in place.
    fn keeps_its_buffer(response: Bytes) {
        let at = response.as_ptr();
        let mut expected = response.to_vec();
        expected[2] = VERSION_V2;
        let patched = response_for_version(response, VERSION_V2);
        assert_eq!(patched.as_ptr(), at, "the sole holder's buffer is reused");
        assert_eq!(patched[..], expected[..], "the version byte is set");
    }

    #[test]
    fn a_copied_response_held_alone_keeps_its_buffer() {
        keeps_its_buffer(Bytes::copy_from_slice(&skeg_proto::encode_ping(7)));
    }

    #[test]
    fn a_response_from_a_vec_held_alone_keeps_its_buffer() {
        keeps_its_buffer(Bytes::from(skeg_proto::encode_ping(7).to_vec()));
    }

    #[test]
    fn an_encoded_response_held_alone_keeps_its_buffer() {
        keeps_its_buffer(skeg_proto::encode_ping(7));
    }

    fn a_frame_and_its_v2() -> (Vec<u8>, Vec<u8>) {
        let frame = skeg_proto::encode_ping(7).to_vec();
        let mut v2 = frame.clone();
        v2[2] = VERSION_V2;
        (frame, v2)
    }

    #[test]
    fn a_response_with_another_holder_is_copied() {
        let (frame, v2) = a_frame_and_its_v2();
        let whole = Bytes::from(frame.clone());
        let patched = response_for_version(whole.clone(), VERSION_V2);
        assert_eq!(
            whole[..],
            frame[..],
            "the other holder still reads its version"
        );
        assert_eq!(patched[..], v2[..], "the version byte is set");
    }

    #[test]
    fn a_response_viewing_a_longer_buffer_is_copied() {
        let (frame, v2) = a_frame_and_its_v2();
        let mut longer = frame.clone();
        longer.extend_from_slice(b"beside");
        let buffer = Bytes::from(longer.clone());
        let patched = response_for_version(buffer.slice(..frame.len()), VERSION_V2);
        assert_eq!(
            buffer[..],
            longer[..],
            "the other holder still reads its version"
        );
        assert_eq!(patched[..], v2[..], "the version byte is set");
    }

    #[test]
    fn a_static_response_is_copied() {
        let (frame, v2) = a_frame_and_its_v2();
        let stored: &'static [u8] = Box::leak(frame.clone().into_boxed_slice());
        let patched = response_for_version(Bytes::from_static(stored), VERSION_V2);
        assert_eq!(
            stored,
            &frame[..],
            "the other holder still reads its version"
        );
        assert_eq!(patched[..], v2[..], "the version byte is set");
    }

    /// A v1 response is the encoder's, untouched, even with another holder.
    #[test]
    fn a_v1_response_is_passed_through() {
        let response = skeg_proto::encode_ping(7);
        let held = response.clone();
        let passed = response_for_version(response, VERSION_V1);
        assert_eq!(
            passed.as_ptr(),
            held.as_ptr(),
            "a v1 response keeps the encoder's buffer"
        );
    }

    #[test]
    fn v1_pq_discriminator_is_rejected_instead_of_becoming_tq1() {
        assert_eq!(
            native_vindex_kind_is_allowed(VERSION_V1, 3),
            Err("native v1 kind 3 is PQ; use RESP3 or native v2")
        );
    }

    #[test]
    fn v2_turboquant_discriminators_are_accepted() {
        assert_eq!(native_vindex_kind_is_allowed(VERSION_V2, 3), Ok(()));
        assert_eq!(native_vindex_kind_is_allowed(VERSION_V2, 5), Ok(()));
    }

    /// Feed one encoded request through the real dispatcher and return the
    /// response frame. The native path has no tenant of its own - it is always
    /// tenant 0 with the client's raw name - so this is the door a crafted
    /// scope prefix would walk through if the name went unchecked.
    async fn native_roundtrip(shards: &ShardSet, request: Bytes) -> Frame {
        native_roundtrip_held(shards, request).await.0
    }

    /// As above, plus the bytes the connection's budget still holds when the
    /// dispatch returns. That number is local to this budget - no concurrent
    /// test can move it - which is what makes "the store was never read" a
    /// deterministic assertion rather than a threshold over a process-wide
    /// counter.
    async fn native_roundtrip_held(shards: &ShardSet, request: Bytes) -> (Frame, u64) {
        let mut parser = FrameParser::new();
        let mut buf = BytesMut::from(&request[..]);
        let frame = parser
            .feed(&mut buf)
            .expect("the request must parse")
            .expect("one whole frame");
        // A budget with no ceiling: these tests are about what the dispatcher
        // DOES, not about what admission refuses, and the read preflight has
        // its own tests over real sockets in `tests/read_preflight.rs`.
        let ingress = std::sync::Arc::new(crate::ingress::IngressBudget::new(
            std::sync::Arc::new(
                crate::memory::MemoryGovernor::new(
                    std::sync::Arc::new(UnlimitedMemory),
                    None,
                    Some(0),
                )
                .expect("a governor over unlimited headroom"),
            ),
            None,
            None,
            None,
            u64::from(u32::MAX),
        ));
        let mut budget = ingress.try_accept().expect("a connection budget");
        let response = dispatch(
            &frame,
            shards,
            &mut crate::resp3_handler::ReadAdmission::new(&mut budget, 0)
                .with_reply_cap(NATIVE_REPLY_CAP),
            true,
        )
        .await
        .expect("a response");
        let held = budget.held_bytes();
        let mut parser = FrameParser::new();
        let mut buf = BytesMut::from(&response[..]);
        let frame = parser
            .feed(&mut buf)
            .expect("the response must parse")
            .expect("one whole frame");
        (frame, held)
    }

    /// The native wire has no tenant: its keys are the anonymous subject's.
    /// A SET of the bytes of T's id followed by `k` stores the anonymous key,
    /// never T's `k`, and GET and DEL reach that same key.
    #[tokio::test]
    async fn the_native_wire_reads_and_writes_the_anonymous_subjects_keys() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let t: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let spelled = [&t.to_le_bytes()[..], b"k"].concat();
        native_roundtrip(
            &shards,
            skeg_proto::encode_set(1, &spelled, b"v", Flags::empty()),
        )
        .await;
        assert_eq!(
            shards
                .get(&skeg_core::keyspace::stored(t, b"k"))
                .await
                .unwrap(),
            None,
            "T's key"
        );
        assert_eq!(
            shards
                .get(&skeg_core::keyspace::stored(0, &spelled))
                .await
                .unwrap()
                .as_deref(),
            Some(&b"v"[..])
        );
        let got = native_roundtrip(&shards, skeg_proto::encode_get(2, &spelled)).await;
        assert!(got.payload.ends_with(b"v"), "{got:?}");
        native_roundtrip(&shards, skeg_proto::encode_del(3, &spelled)).await;
        assert_eq!(
            shards
                .get(&skeg_core::keyspace::stored(0, &spelled))
                .await
                .unwrap(),
            None
        );
    }

    /// A 0.7 store converted with its long keys declared anonymous, then
    /// served: the native wire, whose keys are the anonymous subject's, reads
    /// the key whole - sixteen zeros included - and nothing under a stripped
    /// prefix.
    #[test]
    fn a_converted_store_serves_its_anonymous_history_over_the_native_wire() {
        use crate::convert::{PrefixedKeys, test_store};
        const N: usize = 2;
        let t: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let spelled = [&t.to_le_bytes()[..], b"k"].concat();
        let zeros = [&[0u8; 16][..], b"z"].concat();
        let (src, out) = (
            tempfile::TempDir::new().unwrap(),
            tempfile::TempDir::new().unwrap(),
        );
        test_store::write(src.path(), N, &[]);
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            test_store::put_routed(
                src.path(),
                N,
                &[
                    (spelled.clone(), b"v".to_vec()),
                    (zeros.clone(), b"zv".to_vec()),
                ],
            )
            .await;
            test_store::ensure_logs(src.path(), N).await;
        });
        let to = out.path().join("converted");
        let report = crate::convert::run_with(
            src.path(),
            &to,
            PrefixedKeys::Anonymous,
            crate::convert::DEFAULT_BUDGET,
        );
        assert!(
            matches!(report.outcome, crate::convert::Outcome::Verified(_)),
            "{:?}",
            report.outcome
        );
        let none = crate::conversion_marker::Security {
            auth: crate::conversion_marker::Declared::None,
            quotas: crate::conversion_marker::Declared::None,
        };
        crate::convert::declare(&to, &none).unwrap();
        rt.block_on(async {
            let shards = ShardSet::open(&to, N).unwrap();
            let got = native_roundtrip(&shards, skeg_proto::encode_get(1, &spelled)).await;
            assert!(got.payload.ends_with(b"v"), "{got:?}");
            let got = native_roundtrip(&shards, skeg_proto::encode_get(2, &zeros)).await;
            assert!(got.payload.ends_with(b"zv"), "{got:?}");
            let got = native_roundtrip(&shards, skeg_proto::encode_get(3, b"z")).await;
            assert_eq!(
                err_message(&got),
                "key not found",
                "zeros taken for an owner"
            );
            shards.shutdown().await.unwrap();
        });
    }

    /// A memory source that reports no ceiling, so the governor never refuses.
    #[derive(Debug)]
    struct UnlimitedMemory;

    impl crate::memory::MemorySource for UnlimitedMemory {
        fn headroom(&self) -> crate::memory::Headroom {
            crate::memory::Headroom::Unlimited
        }
    }

    /// `[u8 code][u8 len][msg]` - the shape `encode_err` writes.
    fn err_message(frame: &Frame) -> String {
        assert_eq!(frame.header.op, skeg_proto::Op::Err, "expected an error");
        let n = frame.payload[1] as usize;
        String::from_utf8_lossy(&frame.payload[2..2 + n]).into_owned()
    }

    #[tokio::test]
    async fn a_native_create_cannot_spell_another_tenants_scope() {
        // `VINDEX.CREATE "<32 hex of B>::x"` over the binary protocol. There is
        // no AUTH here and never was: the handler passes the raw name to
        // `vindex_create` with tenant 0, so the refusal has to live at the
        // ShardSet door or it does not exist for this protocol at all.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let squat = format!("{}::x", "2a".repeat(16));

        let frame = native_roundtrip(
            &shards,
            skeg_proto::encode_vindex_create_v2(7, &squat, 8, 0, 0, 0),
        )
        .await;
        let msg = err_message(&frame);
        assert!(
            msg.contains("must not contain '::'"),
            "the native door must refuse the scope separator, got: {msg}"
        );

        let rows = shards.vindex_list().await.unwrap();
        assert!(
            !rows.iter().any(|r| r.name == squat),
            "the refused name must not exist: {rows:?}"
        );
    }

    /// A native search waiting on its shard is not inside its span: between
    /// two polls the thread's current span is not `vsearch`, so another task
    /// polled on this thread is not attributed to the search.
    #[tokio::test]
    async fn a_waiting_native_search_leaves_its_span() {
        use crate::failpoint::{SearchFailpoint, arm_search_gate_at, release_search_gate_at};
        use std::future::Future;
        // Gates are keyed by index name, process wide: no other test uses this.
        const NAME: &str = "span-wait";
        let _subscriber = tracing::subscriber::set_default(tracing_subscriber::registry());
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let created = native_roundtrip(
            &shards,
            skeg_proto::encode_vindex_create_v2(7, NAME, 8, 0, 0, 0),
        )
        .await;
        assert_eq!(
            created.header.op,
            skeg_proto::Op::Ok,
            "{}",
            err_message(&created)
        );
        let query = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // The shard keeps its answer until it is released, so the first poll
        // always leaves the search waiting.
        arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, NAME);
        let mut search = std::pin::pin!(native_roundtrip(
            &shards,
            skeg_proto::encode_vsearch(8, NAME, 1, &query)
        ));
        let first = search
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        let current = tracing::Span::current().metadata().map(|m| m.name());
        release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, NAME);
        assert!(first.is_pending(), "the shard answered while it was held");
        assert_ne!(
            current,
            Some("vsearch"),
            "the vsearch span stays entered while its future waits"
        );
        let frame = search.await;
        assert_eq!(
            frame.header.op,
            skeg_proto::Op::Ok,
            "the search answers once polled again"
        );
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn trained_contract_native_v1_v2_refuse_disk_substitution() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        for kind in [0, 2] {
            let requests = [
                skeg_proto::encode_vindex_create_v1(7, "unsupported", 8, kind, 1),
                skeg_proto::encode_vindex_create_v2(8, "unsupported", 8, kind, 1, 1),
            ];
            for request in requests {
                let frame = native_roundtrip(&shards, request).await;
                assert_eq!(frame.header.op, skeg_proto::Op::Err);
                assert!(err_message(&frame).contains("not supported by the disk backend"));
                assert!(
                    shards
                        .vindex_info_scoped("unsupported")
                        .await
                        .unwrap()
                        .is_none()
                );
            }
        }
        shards.shutdown().await.unwrap();
    }

    /// The native wire states the same backend/persistence contract RESP3
    /// does, refusal for refusal - the two protocols must not disagree
    /// about which combinations exist.
    #[tokio::test]
    async fn a_native_create_states_backend_and_persistence_separately() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();

        // flat + ephemeral: accepted, and the pairing a client says out loud.
        let frame = native_roundtrip(
            &shards,
            skeg_proto::encode_vindex_create_v2(7, "eph", 8, 0, 0, 0),
        )
        .await;
        assert_eq!(
            frame.header.op,
            skeg_proto::Op::Ok,
            "flat+ephemeral must be accepted: {}",
            err_message(&frame)
        );
        // The create is only half the contract: INFO must report back the
        // pairing that was asked for, so a version branch that read the
        // payload as the other shape would be visible here and not only in
        // the decoder's own unit test.
        let info = shards
            .vindex_info_scoped("eph")
            .await
            .unwrap()
            .expect("the accepted index exists");
        assert_eq!(
            (info.backend, info.persistence),
            (0, crate::shard::Persistence::Ephemeral),
            "INFO must report flat+ephemeral, got {:?}/{:?}",
            info.backend,
            info.persistence
        );

        // The other accepted pairing, through the same V2 path: if the two
        // bytes were swapped or defaulted, one of these two reads is wrong.
        let frame = native_roundtrip(
            &shards,
            skeg_proto::encode_vindex_create_v2(7, "dur", 8, 1, 1, 1),
        )
        .await;
        assert_eq!(
            frame.header.op,
            skeg_proto::Op::Ok,
            "disk+durable must be accepted: {}",
            err_message(&frame)
        );
        let info = shards
            .vindex_info_scoped("dur")
            .await
            .unwrap()
            .expect("the accepted index exists");
        assert_eq!(
            (info.backend, info.persistence),
            (1, crate::shard::Persistence::Durable),
            "INFO must report disk+durable, got {:?}/{:?}",
            info.backend,
            info.persistence
        );

        for (case, name, backend, persistence, expect) in [
            ("durable flat", "r1", 0u8, 1u8, "a flat index is ephemeral"),
            ("ephemeral disk", "r2", 1, 0, "not offered"),
            ("unknown persistence", "r3", 0, 9, "persistence must be"),
        ] {
            let frame = native_roundtrip(
                &shards,
                skeg_proto::encode_vindex_create_v2(7, name, 8, 0, backend, persistence),
            )
            .await;
            let msg = err_message(&frame);
            assert!(
                msg.contains(expect),
                "{case}: the refusal must name the reason, got: {msg}"
            );
            let rows = shards.vindex_list().await.unwrap();
            assert!(
                !rows.iter().any(|r| r.name == name),
                "{case}: a refused create must leave no index"
            );
        }
    }

    /// V1 already shipped the four-field disk create.  `PERSISTENCE` is a
    /// V2 payload extension, not a reason to make an existing durable create
    /// unreadable; its only unambiguous V1 meaning is disk+durable.
    #[tokio::test]
    async fn a_native_v1_disk_create_keeps_its_durable_contract() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let name = b"old-disk";
        let mut payload = BytesMut::new();
        payload.extend_from_slice(&(name.len() as u16).to_le_bytes());
        payload.extend_from_slice(name);
        payload.extend_from_slice(&8_u32.to_le_bytes());
        payload.extend_from_slice(&[1, 1]); // int8, disk: a shipped V1 shape the disk backend still builds
        let request = skeg_proto::encode_frame_versioned(
            VERSION_V1,
            skeg_proto::Op::VindexCreate,
            skeg_proto::Flags::empty(),
            7,
            &payload,
        );
        let reply = native_roundtrip(&shards, request).await;
        assert_eq!(
            reply.header.op,
            skeg_proto::Op::Ok,
            "a pre-persistence V1 disk create must remain durable, got: {}",
            err_message(&reply)
        );
        drop(shards);
        let reopened = ShardSet::open(dir.path(), 1).unwrap();
        assert!(
            reopened
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|row| row.name == "old-disk"),
            "the accepted V1 create must have been registered as durable"
        );
        drop(reopened);

        // The other half of the same contract: a V1 four-field create is
        // disk+durable or nothing.  Read as "backend flat, persistence
        // whatever the server prefers" it would hand a V1 client an index
        // that vanishes on restart, through a version that has no way to
        // say so.
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let name = b"old-flat";
        let mut payload = BytesMut::new();
        payload.extend_from_slice(&(name.len() as u16).to_le_bytes());
        payload.extend_from_slice(name);
        payload.extend_from_slice(&8_u32.to_le_bytes());
        payload.extend_from_slice(&[0, 0]); // f32, flat
        let request = skeg_proto::encode_frame_versioned(
            VERSION_V1,
            skeg_proto::Op::VindexCreate,
            skeg_proto::Flags::empty(),
            7,
            &payload,
        );
        let reply = native_roundtrip(&shards, request).await;
        assert_eq!(
            reply.header.op,
            skeg_proto::Op::Err,
            "V1 has no flat create, got {reply:?}"
        );
        let message = err_message(&reply);
        assert!(
            message.contains("native v2"),
            "the refusal must name the version that has flat, got: {message}"
        );
        assert!(
            !shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|row| row.name == "old-flat"),
            "a refused V1 flat create must leave no index"
        );
    }

    /// V1 cannot opt into an index whose data deliberately disappears after
    /// restart.  The explicit persistence byte belongs to the V2 payload;
    /// accepting it in a V1 frame creates a new semantic through a protocol
    /// version that cannot advertise or negotiate it.
    #[tokio::test]
    async fn a_native_v1_create_cannot_smuggle_in_ephemeral_flat() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        // The encoders are versioned, so this hostile shape has to be built
        // by hand: a V2 payload, carrying the persistence byte, re-stamped
        // into a V1 frame.  That is exactly what a version-insensitive
        // decoder would accept, and what a truncated-frame parser error
        // would not catch.
        let v2 = skeg_proto::encode_vindex_create_v2(7, "v1-flat", 8, 0, 0, 0);
        let smuggled = skeg_proto::encode_frame_versioned(
            skeg_proto::VERSION_V1,
            skeg_proto::Op::VindexCreate,
            skeg_proto::Flags::empty(),
            7,
            &v2[skeg_proto::HEADER_LEN..],
        );
        let reply = native_roundtrip(&shards, smuggled).await;
        assert_eq!(
            reply.header.op,
            skeg_proto::Op::Err,
            "V1 must not create an ephemeral index, got {reply:?}"
        );
        let message = err_message(&reply);
        assert!(
            message.contains("native v2"),
            "V1 must direct an ephemeral-flat caller to V2, got: {message}"
        );
        assert!(
            !shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|row| row.name == "v1-flat"),
            "a V1 request must not create an ephemeral index"
        );

        // The same smuggled shape over disk, where the byte's refusal is
        // the only thing that can catch it: a decoder reading V1 by length
        // would drop the persistence byte, and "disk with no byte" is a
        // valid durable create - so an explicit disk+ephemeral request
        // would come back Ok, having quietly created the opposite index.
        let v2 = skeg_proto::encode_vindex_create_v2(7, "v1-disk-eph", 8, 0, 1, 0);
        let smuggled = skeg_proto::encode_frame_versioned(
            skeg_proto::VERSION_V1,
            skeg_proto::Op::VindexCreate,
            skeg_proto::Flags::empty(),
            7,
            &v2[skeg_proto::HEADER_LEN..],
        );
        let reply = native_roundtrip(&shards, smuggled).await;
        assert_eq!(
            reply.header.op,
            skeg_proto::Op::Err,
            "V1 must not answer a persistence request at all, got {reply:?}"
        );
        assert!(
            !shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|row| row.name == "v1-disk-eph"),
            "a refused V1 request must not leave the index it did not ask for"
        );
    }

    /// The native wire names no metric, so it must rank and score by the one
    /// the index was made with.
    #[tokio::test]
    async fn a_native_search_answers_in_a_flat_index_metric() {
        use skeg_vector::{QuantKind, Space};
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let query = [1.0f32, 0.5, 0.25, 0.0];
        // The longer a row, the wider its angle to the query: cosine and the
        // inner product rank them in opposite orders.
        let rows: Vec<[f32; 4]> = (0..40u8)
            .map(|i| {
                let t = f32::from(i);
                [1.0 + t, 0.5 + 2.0 * t, 0.25, t]
            })
            .collect();
        for (space, name) in [(Space::Dot, "dot"), (Space::L2, "l2")] {
            for (kind, code) in [
                (QuantKind::F32, "f32"),
                (QuantKind::TurboQuant { bits: 2 }, "tq2"),
                (QuantKind::TurboQuant { bits: 4 }, "tq4"),
            ] {
                let index = format!("{name}-{code}");
                shards
                    .vindex_create_scoped_flat(
                        &index,
                        4,
                        kind.to_wire().unwrap(),
                        crate::shard::Persistence::Ephemeral,
                        space,
                    )
                    .await
                    .unwrap();
                for (id, row) in rows.iter().enumerate() {
                    let request = skeg_proto::encode_vset(
                        1,
                        &index,
                        id as u64,
                        row,
                        skeg_proto::Flags::empty(),
                    );
                    let reply = native_roundtrip(&shards, request).await;
                    assert_eq!(reply.header.op, skeg_proto::Op::Ok, "{index}: {reply:?}");
                }
                let request = skeg_proto::encode_vsearch(2, &index, 5, &query);
                let reply = native_roundtrip(&shards, request).await;
                assert_eq!(reply.header.op, skeg_proto::Op::Ok, "{index}: {reply:?}");
                let mut want: Vec<(u64, f32)> = rows
                    .iter()
                    .enumerate()
                    .map(|(id, row)| (id as u64, space.similarity(&query, row)))
                    .collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                want.truncate(5);
                let got = skeg_proto::decode_vsearch_response(&reply.payload);
                assert_eq!(got, want, "{index}");
            }
        }
        shards.shutdown().await.unwrap();
    }

    /// `native_persistence` refuses a V1 frame carrying the byte on its own,
    /// without relying on the decoder having refused it first. The two
    /// checks are not redundant: the decoder guards the wire shape, this
    /// guards the meaning, and either one alone would let a future caller
    /// hand V1 a persistence it cannot negotiate.
    #[test]
    fn v1_cannot_carry_a_persistence_even_when_the_decoder_hands_one_over() {
        for backend in [0u8, 1] {
            for persistence in [0u8, 1] {
                let err = native_persistence(VERSION_V1, backend, Some(persistence))
                    .expect_err("V1 has no persistence field");
                assert!(
                    err.contains("native v2"),
                    "backend {backend}, persistence {persistence}:                      the refusal must name the version that has it, got: {err}"
                );
            }
        }
        // V2 is where the same pairings are decided on their merits.
        assert_eq!(
            native_persistence(VERSION_V2, 0, Some(0)),
            Ok(Persistence::Ephemeral)
        );
        assert_eq!(
            native_persistence(VERSION_V2, 1, Some(1)),
            Ok(Persistence::Durable)
        );
    }

    /// A native MGET whose values exceed one frame is refused by preflight
    /// before any value is fetched.
    #[tokio::test]
    async fn a_native_mget_reply_that_would_not_fit_one_frame_is_refused_before_the_fetch() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let value = vec![7u8; 1 << 20];
        let keys: Vec<Vec<u8>> = (0..20u8).map(|i| vec![b'k', i]).collect();
        for k in &keys {
            shards
                .set(
                    &skeg_core::keyspace::stored(0, k),
                    &value,
                    Durability::Relaxed,
                )
                .await
                .unwrap();
        }
        let refs: Vec<&[u8]> = keys.iter().map(std::vec::Vec::as_slice).collect();
        let (frame, held) = native_roundtrip_held(&shards, skeg_proto::encode_mget(9, &refs)).await;
        let msg = err_message(&frame);
        assert!(
            msg.contains("reply bytes in one frame"),
            "20 MiB of values must be refused as one frame: {msg}"
        );
        // The reply is reserved against the connection's budget immediately
        // before the values are fetched, so a fetch that ran leaves its
        // reservation here. Reading it from THIS budget rather than from a
        // process-wide counter is what makes the assertion deterministic: a
        // concurrent test reading a megabyte of its own cannot reach it.
        assert!(
            held < value.len() as u64,
            "the reply was reserved and the store read: {held} bytes held, \
             one value is {}",
            value.len()
        );
    }

    #[tokio::test]
    async fn no_native_op_can_address_a_tenant_scoped_index() {
        // Closing the CREATE door stops a client MAKING a key that reads as
        // another tenant's. It does not stop one NAMING a key that already
        // exists: a tenant's index, created over RESP3 from an authenticated
        // id, is a plain string to the native listener, which has no tenant of
        // its own and passes the name straight through. So VGET reads that
        // tenant's vectors, VSET writes into its index, and VDEL / VINDEX.DROP
        // destroy them - from a connection that never authenticated as anyone.
        //
        // Every native arm that takes an index name refuses the separator, and
        // this walks all of them: one arm left out is one whole op still open.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        // The victim: created the way the RESP3 layer creates it, with a
        // prefix the server wrote from an id it authenticated.
        let theirs = format!("{}::idx", "2a".repeat(16));
        shards.vindex_create_scoped(&theirs, 4, 0, 0).await.unwrap();
        shards
            .vset(&theirs, 1, vec![1.0, 0.0, 0.0, 0.0], 0x2a2a, None, None)
            .await
            .unwrap();

        for (op, request) in [
            ("VGET", skeg_proto::encode_vget(1, &theirs, 1)),
            (
                "VSET",
                skeg_proto::encode_vset(2, &theirs, 1, &[0.0, 1.0, 0.0, 0.0], Flags::empty()),
            ),
            ("VDEL", skeg_proto::encode_vdel(3, &theirs, 1)),
            (
                "VSEARCH",
                skeg_proto::encode_vsearch(4, &theirs, 1, &[1.0, 0.0, 0.0, 0.0]),
            ),
            ("VINDEX.DROP", skeg_proto::encode_vindex_drop(5, &theirs)),
        ] {
            let frame = native_roundtrip(&shards, request).await;
            let msg = err_message(&frame);
            assert!(
                msg.contains("must not contain '::'"),
                "native {op} reached another tenant's index; answered: {msg}"
            );
        }

        // Nothing moved: the index is still catalogued and the row still holds
        // the vector it was written with.
        let rows = shards.vindex_list().await.unwrap();
        assert!(
            rows.iter().any(|r| r.name == theirs),
            "the tenant's index was dropped from the native listener: {rows:?}"
        );
        assert_eq!(
            shards.vget(&theirs, 1).await.unwrap(),
            Some(vec![1.0, 0.0, 0.0, 0.0]),
            "the tenant's row was overwritten or deleted from the native listener"
        );
    }

    #[tokio::test]
    async fn native_vindex_list_does_not_name_other_tenants_indexes() {
        // The last asymmetry between the two handlers over one store. RESP3
        // hides every `::` name from an anonymous connection; the native arm
        // listed the lot - scoped name, dim, kind and vector count for every
        // index of every tenant, to a connection that authenticated as nobody.
        // The scoped name IS the tenant id in hex, so the listing enumerates
        // the tenants as well as their indexes.
        //
        // Metadata only - the ops themselves refuse `::` - but two handlers on
        // one store answering differently is a defect, not a decision.
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        let theirs = format!("{}::idx", "2a".repeat(16));
        shards.vindex_create_scoped(&theirs, 4, 0, 0).await.unwrap();
        shards.vindex_create("mine", 4, 0, 0).await.unwrap();

        let frame = native_roundtrip(&shards, skeg_proto::encode_vindex_list(1)).await;
        assert_eq!(frame.header.op, skeg_proto::Op::Ok, "expected a listing");
        let rows = skeg_proto::decode_vindex_list_response(&frame.payload);
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        assert!(
            !names.iter().any(|n| n.contains("::")),
            "the native listing names another tenant's index: {names:?}"
        );
        assert!(
            names.contains(&"mine"),
            "hiding scoped names must not hide this listener's own: {names:?}"
        );
    }
}
