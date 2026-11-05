// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Select a representation without silently changing what the caller asked for.
use skeg_vector::QuantKind;

/// The incremental disk builder supports Int8 and the three data-independent
/// `TurboQuant` layouts. Flat indexes preserve any wire-representable kind.
/// PQ has no registry encoding or qualified durable model in this server.
pub(crate) fn select_create_kind(kind: QuantKind, disk: bool) -> Option<QuantKind> {
    match kind {
        QuantKind::F32 | QuantKind::Binary if !disk => Some(kind),
        QuantKind::Int8 => Some(kind),
        QuantKind::TurboQuant { bits: 1 | 2 | 4 } => Some(kind),
        QuantKind::Pq { .. } => None,
        QuantKind::F32 | QuantKind::Binary | QuantKind::TurboQuant { .. } => None,
    }
}

/// A recorded byte always wins, including refusal of an unknown byte. Only
/// absence consults the legacy default; PQ cannot be reconstructed and then
/// reported as Int8. This is also used by lazy reopen after eviction.
pub(crate) fn resolve_open_kind(recorded: Option<u8>, legacy: QuantKind) -> Option<QuantKind> {
    match recorded {
        Some(byte) => QuantKind::from_wire(byte),
        None => legacy.to_wire().map(|_| legacy),
    }
}

pub(crate) fn validate_wire_create(kind: u8, backend: u8) -> Result<QuantKind, super::ShardError> {
    let disk = match backend {
        0 => false,
        1 => true,
        other => {
            return Err(super::ShardError::InvalidRequest(format!(
                "unknown vindex backend {other}"
            )));
        }
    };
    let requested = QuantKind::from_wire(kind)
        .ok_or_else(|| super::ShardError::InvalidRequest(format!("unknown vindex kind {kind}")))?;
    select_create_kind(requested, disk).ok_or_else(|| super::ShardError::InvalidRequest(format!(
        "kind {requested:?} is not supported by the disk backend; use int8, tq1, tq2 or tq4, or choose the flat backend"
    )))
}
