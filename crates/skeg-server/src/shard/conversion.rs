//! What only the converter does to a store: write a record the user's KV
//! path refuses, and read back everything the store holds to verify it.
//! Both are refused on a store not opened by
//! [`ShardSet::open_for_conversion`].

use bytes::Bytes;
use skeg_core::Durability;

use super::worker::WorkerCx;
use super::{BlobScope, ShardError, ShardReq, ShardResp, ShardSet, read_payload_blob, shard_for, unscope_key};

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

fn not_converting() -> ShardError {
    ShardError::InvalidRequest("only a store opened for its conversion takes this".to_owned())
}

impl ShardSet {
    /// Write `value` at `key` as the source held it, the reserved namespace
    /// included: a record of the source the user's KV path would refuse to
    /// write, carried as it was.
    ///
    /// # Errors
    ///
    /// A store not opened for its conversion, or the write's own error.
    pub(crate) async fn set_converted(&self, key: &[u8], value: &[u8]) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        let req = ShardReq::SetConverted(Bytes::copy_from_slice(key), Bytes::copy_from_slice(value));
        match self.call(shard_for(key, self.inner.n), req).await? {
            ShardResp::Done => Ok(()),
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
    // ponytail: the whole shard in memory, enough for verifying a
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
