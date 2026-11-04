// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The offline inspection's two pure kernels: the order of an index's rows
//! across shards, and the bytes one row adds to the digest. No I/O and no
//! type of this crate, so a proof can compile this file as it stands.

/// A payload value as the filters see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FieldValue<'a> {
    Int(i64),
    Keyword(&'a str),
}

/// A row of the merge: `(id, version, shard)`.
pub(crate) type MergedRow = (u64, u64, usize);
/// An id current on two shards: `(id, one shard, another)`.
pub(crate) type SharedId = (u64, usize, usize);

/// The current rows of one index, one list per shard, as `(id, version)`,
/// into one list by id: `(id, version, shard)`.
///
/// Domain: within a shard an id appears once - the shard's current copies,
/// its layers already resolved by precedence. An id current on two shards is
/// refused, as `Err((id, one shard, the other))`, rather than one of the two
/// picked.
pub(crate) fn merge_ids(per_shard: Vec<Vec<(u64, u64)>>) -> Result<Vec<MergedRow>, SharedId> {
    let mut all: Vec<MergedRow> = per_shard
        .into_iter()
        .enumerate()
        .flat_map(|(s, rows)| rows.into_iter().map(move |(id, version)| (id, version, s)))
        .collect();
    all.sort_unstable();
    refuse_shared_ids(&all)?;
    Ok(all)
}

/// Over rows sorted by id: `Err((id, one shard, another))` for the first id
/// held by more than one row, `Ok` when every id is held once.
pub(crate) fn refuse_shared_ids(sorted: &[MergedRow]) -> Result<(), SharedId> {
    for w in sorted.windows(2) {
        if w[0].0 == w[1].0 {
            return Err((w[0].0, w[0].2, w[1].2));
        }
    }
    Ok(())
}

/// Append one row's bytes: little-endian, a fixed sequence of parts, each
/// either of fixed width or self-delimiting - a length before bytes, a type
/// before a value, a tag before a payload. A float is its bit pattern.
/// Lengths are below 2^32 (a vector's dimension, a payload's bytes, a
/// field's name).
pub(crate) fn encode_row(
    out: &mut Vec<u8>,
    id: u64,
    version: u64,
    vector: &[f32],
    blob: Option<&[u8]>,
    fields: &[(&str, FieldValue<'_>)],
) {
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    put_len(out, vector.len());
    for x in vector {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    put_blob(out, blob);
    put_len(out, fields.len());
    for (k, v) in fields {
        put_bytes(out, k.as_bytes());
        put_value(out, *v);
    }
}

fn put_len(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

/// Bytes, their length first.
pub(crate) fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_len(out, b.len());
    out.extend_from_slice(b);
}

/// A value, its type first.
pub(crate) fn put_value(out: &mut Vec<u8>, v: FieldValue<'_>) {
    match v {
        FieldValue::Int(n) => {
            out.push(1);
            out.extend_from_slice(&n.to_le_bytes());
        }
        FieldValue::Keyword(s) => {
            out.push(2);
            put_bytes(out, s.as_bytes());
        }
    }
}

/// A payload or its absence, told apart by a tag.
pub(crate) fn put_blob(out: &mut Vec<u8>, blob: Option<&[u8]>) {
    match blob {
        None => out.push(0),
        Some(b) => {
            out.push(1);
            put_bytes(out, b);
        }
    }
}
