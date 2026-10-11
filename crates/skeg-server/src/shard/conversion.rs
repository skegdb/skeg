//! What only the converter does to a store: write a record the user's KV
//! path refuses, and read back everything the store holds to verify it.
//! Both are refused on a store not opened by
//! [`ShardSet::open_for_conversion`].

use bytes::Bytes;
use skeg_core::Durability;

use super::worker::WorkerCx;
use super::{
    BlobScope, IndexGeneration, Persistence, ShardError, ShardReq, ShardResp, ShardSet, read_payload_blob, shard_for,
    unscope_key,
};

/// One shard as the verification reads it: every KV key (payload blobs
/// included), and per index its generation and its live rows with their
/// version and the payload a read of the row serves.
#[derive(Debug, Default)]
pub(crate) struct ShardContents {
    pub keys: Vec<Vec<u8>>,
    pub indexes: Vec<IndexContents>,
}

#[derive(Debug)]
pub(crate) struct IndexContents {
    pub name: String,
    pub generation: u128,
    pub rows: Vec<(u64, u64, Option<Bytes>)>,
}

/// What any request holds in flight besides its own fields: the reply's
/// oneshot and the worker's task, whose future is all of `process`.
// A declared allowance - both sizes are the compiler's; the process watch
// over converted writes held in flight fails if they outgrow it.
pub(crate) const REQUEST_IN_FLIGHT: usize = 6 << 10;

/// What a request with no data of its own holds in flight on a store being
/// converted: the request and [`REQUEST_IN_FLIGHT`].
pub(crate) fn request_bytes() -> u64 {
    (std::mem::size_of::<ShardReq>() + REQUEST_IN_FLIGHT) as u64
}

/// What a `vmset` of `n` rows holds beside the rows it carries: one answer
/// slot per row, and up to [`super::VMSET_INFLIGHT`] rows in flight, each a
/// task that sends its own request. `None` on overflow.
pub(crate) fn vmset_in_flight_bytes(n: usize) -> Option<u64> {
    let answers = n.checked_mul(std::mem::size_of::<Option<Result<(), ShardError>>>())?;
    let flight = n.min(super::VMSET_INFLIGHT).checked_mul(std::mem::size_of::<ShardReq>().checked_add(REQUEST_IN_FLIGHT)?)?;
    u64::try_from(answers.checked_add(flight)?).ok()
}

/// What a converted row holds while it is written, the payload's blob
/// included: the request and the vector and payload it carries, the WAL
/// record that encodes the vector, and the blob's key, record and
/// write-through copy, and the request's [`REQUEST_IN_FLIGHT`]. `None` on
/// overflow.
pub(crate) fn row_write_bytes(name: &str, dim: usize, payload: Option<usize>) -> Option<u64> {
    let mut total = std::mem::size_of::<ShardReq>()
        .checked_add(REQUEST_IN_FLIGHT)?
        .checked_add(name.len())?
        .checked_add(dim.checked_mul(std::mem::size_of::<f32>())?)?
        .checked_add(skeg_vector::insert_record_bytes(dim)?)?;
    if let Some(p) = payload {
        let key = blob_key_len(name)?;
        total = total
            .checked_add(key)?
            .checked_add(skeg_core::record::checked_padded_record_size(key, p)?)?
            .checked_add(p.checked_mul(2)?)?;
    }
    u64::try_from(total).ok()
}

/// What a converted KV record holds while it is written: the request and
/// its in-flight share, the key copied into it and the value it carries,
/// the record the value log encodes and the write-through copy of the
/// value. `None` on overflow.
pub(crate) fn kv_write_bytes(key: usize, value: usize) -> Option<u64> {
    let total = std::mem::size_of::<ShardReq>()
        .checked_add(REQUEST_IN_FLIGHT)?
        .checked_add(key)?
        .checked_add(value)?
        .checked_add(skeg_core::record::checked_padded_record_size(key, value)?)?
        .checked_add(value)?;
    u64::try_from(total).ok()
}

/// What a converted tombstone holds while it is written: the request, its
/// WAL record, the key and record of the blob it reclaims, and the
/// request's [`REQUEST_IN_FLIGHT`].
pub(crate) fn tombstone_write_bytes(name: &str) -> Option<u64> {
    let key = blob_key_len(name)?;
    let total = std::mem::size_of::<ShardReq>()
        .checked_add(REQUEST_IN_FLIGHT)?
        .checked_add(name.len())?
        .checked_add(skeg_vector::insert_record_bytes(0)?)?
        .checked_add(key)?
        .checked_add(skeg_core::record::checked_padded_record_size(key, 0)?)?;
    u64::try_from(total).ok()
}

fn blob_key_len(name: &str) -> Option<usize> {
    super::BLOB_KEY_FIXED.checked_add(name.len())
}

/// [`blob_key_len`] in the converter's units.
pub(crate) fn blob_key_bytes(name: &str) -> Option<u64> {
    blob_key_len(name).and_then(|l| u64::try_from(l).ok())
}

fn short_credit(holds: u64, needs: Option<u64>) -> Option<ShardError> {
    match needs {
        Some(needs) if needs <= holds => None,
        _ => Some(ShardError::InvalidRequest(format!(
            "a converted write's credit of {holds} bytes does not cover what it holds ({needs:?})"
        ))),
    }
}

fn foreign_credit() -> ShardError {
    ShardError::InvalidRequest("a converted write's credit is not the destination's authority's".to_owned())
}

fn not_converting() -> ShardError {
    ShardError::InvalidRequest("only a store opened for its conversion takes this".to_owned())
}

impl ShardSet {
    /// Write `value` at `key` as the source held it, the reserved namespace
    /// included: a record of the source the user's KV path would refuse to
    /// write, carried as it was. `credit` covers [`kv_write_bytes`] and is
    /// held by the write until the shard is done with it, as a row's is;
    /// `key` is the one the request carries, so nothing of the record stays
    /// with the caller past the credit.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, a credit short of what the
    /// write holds or of another authority, or the write's own error.
    pub(crate) async fn set_converted(
        &self,
        key: Bytes,
        value: Bytes,
        credit: crate::memory::MemoryReservation,
    ) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        if !credit.is_of(&self.inner.memory) {
            return Err(foreign_credit());
        }
        if let Some(e) = short_credit(credit.bytes(), kv_write_bytes(key.len(), value.len())) {
            return Err(e);
        }
        let shard = shard_for(&key, self.inner.n);
        let req = ShardReq::Held { req: Box::new(ShardReq::SetConverted(key, value)), credit };
        let answered = self.call(shard, req).await;
        crate::gate_at!(crate::failpoint::PlacementFailpoint::ConvertedRecordAcked, "");
        match answered? {
            ShardResp::Done => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// A credit on this store's authority, for a test that writes what a
    /// conversion writes.
    #[cfg(test)]
    pub(crate) fn test_credit(&self, bytes: u64) -> crate::memory::MemoryReservation {
        self.inner.memory.try_reserve(bytes).expect("a test's credit")
    }

    /// Create a disk index of the source under the generation the source
    /// gave it, `L` included when the source recorded one: a current index
    /// carried, never a new incarnation. Zero is no generation.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, a zero generation, or the
    /// create's own error.
    pub(crate) async fn vindex_create_converted(
        &self,
        scoped: &str,
        dim: u32,
        kind: u8,
        generation: u128,
        l_search: Option<u32>,
    ) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        if generation == 0 {
            return Err(ShardError::InvalidRequest("a carried index's generation is never zero".to_owned()));
        }
        self.vindex_create_of(
            scoped,
            dim,
            kind,
            1,
            Persistence::Durable,
            l_search,
            Some(IndexGeneration::new(generation)),
        )
        .await
    }

    /// Write a row of a carried current index at the version the source
    /// held, with its payload under that version's key - or, `None`, a row
    /// of a legacy index, at the version the shard gives it. `credit` covers
    /// [`row_write_bytes`] and is held by the write until the shard is done
    /// with it, whether it succeeds, fails, or its caller gives up.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, a credit short of what the
    /// write holds, or the write's own error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn vset_converted(
        &self,
        name: &str,
        id: u64,
        vector: Vec<f32>,
        tenant: u128,
        version: Option<u64>,
        payload: Option<Bytes>,
        credit: crate::memory::MemoryReservation,
    ) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        if !credit.is_of(&self.inner.memory) {
            return Err(foreign_credit());
        }
        let needs = row_write_bytes(name, vector.capacity(), payload.as_ref().map(Bytes::len));
        if let Some(e) = short_credit(credit.bytes(), needs) {
            return Err(e);
        }
        let req = ShardReq::Vset {
            name: name.to_owned(),
            id,
            vector,
            tenant,
            limit: None,
            disk_limit: None,
            effect: crate::quota::QuotaEffect::Insert,
            version,
            payload,
        };
        let req = ShardReq::Held { req: Box::new(req), credit };
        match self.call(shard_for(&id.to_le_bytes(), self.inner.n), req).await? {
            ShardResp::Done => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Write a tombstone of a carried current index at the version the
    /// source held - whether or not a row of the id is held. `credit` covers
    /// [`tombstone_write_bytes`], held as [`Self::vset_converted`] holds it.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, a credit short of what the
    /// delete holds, or the delete's own error.
    pub(crate) async fn vdel_converted(
        &self,
        name: &str,
        id: u64,
        tenant: u128,
        version: u64,
        credit: crate::memory::MemoryReservation,
    ) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        if !credit.is_of(&self.inner.memory) {
            return Err(foreign_credit());
        }
        if let Some(e) = short_credit(credit.bytes(), tombstone_write_bytes(name)) {
            return Err(e);
        }
        let req = ShardReq::Vdel {
            name: name.to_owned(),
            id,
            tenant,
            effect: crate::quota::QuotaEffect::Delete,
            version: Some(version),
        };
        let req = ShardReq::Held { req: Box::new(req), credit };
        match self.call(shard_for(&id.to_le_bytes(), self.inner.n), req).await? {
            ShardResp::Existed(_) => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Everything every shard holds, by shard.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, or a shard's error.
    pub(crate) async fn contents(&self) -> Result<Vec<ShardContents>, ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        let mut out = Vec::with_capacity(self.inner.n);
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::Contents).await? {
                ShardResp::Contents(c) => out.push(*c),
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(out)
    }
}

pub(super) async fn on_set_converted(cx: WorkerCx<'_>, key: Bytes, value: Bytes) -> ShardResp {
    // An import stays user data: it never lands in a namespace the shard
    // certified as the engine's, which would make it collectable.
    if let Some(b) = super::blobs::parse_payload_blob_key(&key)
        && b.generation.is_some_and(|g| cx.provenance.lock().certifies(b.name, g.get()))
    {
        return ShardResp::Refused(ShardError::InvalidRequest(
            "an imported record would fall in a certified blob namespace".to_owned(),
        ));
    }
    crate::fp_at!(
        crate::failpoint::WriteFailpoint::ConvertedRecordWrite,
        &String::from_utf8_lossy(&key),
        ShardResp::Err("failpoint: a converted record not written".to_owned())
    );
    match cx.vlog.set(&key, &value, Durability::Kernel).await {
        Ok(()) => ShardResp::Done,
        Err(e) => ShardResp::Err(e.to_string()),
    }
}

pub(super) async fn on_contents(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vlog, vindexes, .. } = cx;
    // The whole shard in memory, enough for verifying a
    // conversion; stream it when a converted store outgrows that.
    let mut keys = vlog.keys();
    keys.sort_unstable();
    type Rows = Vec<(u64, u64)>;
    let indexes: Vec<(String, u128, crate::shard::IndexGeneration, Rows)> = {
        let vs = vindexes.read();
        vs.iter()
            .map(|(name, arc)| {
                let g = arc.read();
                let mut rows: Vec<(u64, u64)> =
                    g.backend.live_ids_with_versions().into_iter().map(|(id, v)| (id, v.get())).collect();
                rows.sort_unstable();
                (name.clone(), g.generation.get(), g.generation, rows)
            })
            .collect()
    };
    let mut out = ShardContents { keys, indexes: Vec::with_capacity(indexes.len()) };
    for (name, generation_bits, generation, rows) in indexes {
        let scope = BlobScope { tenant: unscope_key(&name).0, generation, name: &name };
        let mut read = Vec::with_capacity(rows.len());
        for (id, version) in rows {
            match read_payload_blob(vlog, scope, id, version).await {
                Ok(p) => read.push((id, version, p)),
                Err(e) => return ShardResp::Err(e.to_string()),
            }
        }
        out.indexes.push(IndexContents { name: name.clone(), generation: generation_bits, rows: read });
    }
    out.indexes.sort_by(|a, b| a.name.cmp(&b.name));
    ShardResp::Contents(Box::new(out))
}
