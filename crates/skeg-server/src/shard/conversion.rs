// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Converter-only store operations: write a record the user's KV path
//! refuses, and read back everything the store holds. Both are refused on a
//! store not opened by [`ShardSet::open_for_conversion`].

use bytes::Bytes;
use skeg_core::Durability;

use super::worker::WorkerCx;
use super::{
    BlobScope, IndexGeneration, Persistence, ShardError, ShardReq, ShardResp, ShardSet,
    read_payload_blob, shard_for, unscope_key,
};

/// One shard as verification reads it: every KV key (payload blobs
/// included) and, per index, its generation and live rows with version and
/// served payload.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct ShardContents {
    pub keys: Vec<Vec<u8>>,
    pub indexes: Vec<IndexContents>,
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct IndexContents {
    pub name: String,
    pub generation: u128,
    pub rows: Vec<(u64, u64, Option<Bytes>)>,
}

/// Where a shard's enumeration for verification stands. One walk, in this
/// order: the index declarations by name, each index's rows by name, the
/// keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Phase {
    /// Declarations after this name; `None` from the first.
    Indexes { after: Option<String> },
    /// The rows of `index` from position `at` of its walk, read over `shape`.
    Rows {
        index: String,
        at: usize,
        shape: Option<u64>,
    },
    /// The keys from `at` in the walk of the store's records, read at
    /// `revision`.
    Keys {
        at: skeg_core::vlog::KeyCursor,
        revision: Option<u64>,
    },
}

/// A shard's enumeration, resumable: the phase and the records answered
/// before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cursor {
    pub phase: Phase,
    pub emitted: usize,
}

impl Cursor {
    pub(crate) fn start() -> Self {
        Self {
            phase: Phase::Indexes { after: None },
            emitted: 0,
        }
    }
}

/// One record of a shard's enumeration.
#[derive(Debug)]
pub(crate) enum Record {
    /// An index the shard declares, rows or none.
    Index { name: String, generation: u128 },
    /// A live row with its version and served payload: `None` for none,
    /// distinct from an empty one. The verification reads versions back
    /// row by row ([`RowRead`]); the enumeration's are for its tests.
    Row {
        index: String,
        id: u64,
        #[cfg_attr(not(test), allow(dead_code))]
        version: u64,
        payload: Option<Bytes>,
    },
    /// A key the store holds, payload blobs included.
    Key(Bytes),
}

impl Record {
    /// What the record holds beside its own size.
    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::Index { name, .. } => name.len(),
            Self::Row { index, payload, .. } => {
                index.len() + payload.as_ref().map_or(0, Bytes::len)
            }
            Self::Key(k) => k.len(),
        }
    }
}

/// A row as a point read finds it on its shard.
#[derive(Debug)]
pub(crate) struct RowRead {
    /// The vector, if the row is live.
    pub vector: Option<Vec<f32>>,
    /// The version the index holds for the id: a live row's, a tombstone's,
    /// zero for an id it has never seen.
    pub version: u64,
    /// The generation the shard declares the index under.
    pub generation: u128,
    /// A live row's served payload: `None` for none, distinct from an empty
    /// one.
    pub payload: Option<Bytes>,
}

/// What follows a window.
#[derive(Debug)]
pub(crate) enum Next {
    /// More records, from this cursor.
    More(Cursor),
    /// The walk is complete: every declaration, row and key was answered.
    End,
    /// The next record alone holds more than the window's bytes: this many.
    Oversize(u64),
}

/// An answer and the credit for what it holds. Fields drop in order: the
/// answer first, then the credit.
pub(crate) struct Answered {
    pub resp: ShardResp,
    pub _credit: crate::memory::MemoryReservation,
}

/// A record read back and the credit for it. Fields drop in order: the
/// record first, then the credit.
#[derive(Debug)]
pub(crate) struct ReadBack<T> {
    pub value: T,
    pub _credit: crate::memory::MemoryReservation,
}

/// One answer of a shard's enumeration: at most the asked records, their
/// held bytes within the asked bytes, and the credit asked for them. Fields
/// drop in order: the records first, then the credit.
#[derive(Debug)]
pub(crate) struct Window {
    pub records: Vec<Record>,
    pub next: Next,
    pub _credit: crate::memory::MemoryReservation,
}

/// A current payload blob key's parts: tenant, generation, index, id and
/// version. `None` for any other key, a pre-generation blob's included.
pub(crate) fn payload_blob_of(key: &[u8]) -> Option<(u128, u128, &str, u64, u64)> {
    let b = super::blobs::parse_payload_blob_key(key)?;
    Some((
        b.tenant,
        b.generation?.get(),
        std::str::from_utf8(b.name).ok()?,
        b.id,
        b.version?,
    ))
}

/// What a window of `records` records and `bytes` held bytes holds in all:
/// its records, the read of the store's records in chunks of `bytes`, the
/// worker's batch of row positions, the answer. Its request in flight is
/// [`request_bytes`], held apart. `None` on overflow.
pub(crate) fn window_bytes(records: usize, bytes: usize) -> Option<u64> {
    let total = records
        .checked_mul(std::mem::size_of::<Record>())?
        .checked_add(bytes.checked_mul(2)?)?
        .checked_add(records.checked_mul(std::mem::size_of::<(
            usize,
            u64,
            skeg_vector::VectorVersion,
        )>())?)?
        .checked_add(std::mem::size_of::<Window>())?;
    u64::try_from(total).ok()
}

/// What a request with no data of its own holds in flight on a store being
/// converted: the box the request travels in. The rest of a request is
/// charged by whoever holds it: the held request itself rides in the shard's
/// inbox (its slots charged with the inbox) and then in the worker's task
/// (charged by the worker from the task's size, `worker::admitted_bytes`);
/// the reply's channel carries a promise of its own while the caller holds
/// its end ([`reply_bytes`](super::reply_bytes)); a future that awaits the
/// request is its caller's, charged where the caller keeps it (a writer's
/// set of writes in flight).
pub(crate) fn request_bytes() -> u64 {
    std::mem::size_of::<ShardReq>() as u64
}

/// What a converted row holds while written, payload blob included:
/// [`request_bytes`], the request's name, vector and payload, the vector's
/// WAL record, the blob's key, record and write-through copy. `None` on
/// overflow.
pub(crate) fn row_write_bytes(name: &str, dim: usize, payload: Option<usize>) -> Option<u64> {
    let mut total = std::mem::size_of::<ShardReq>()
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

/// What a converted KV record holds while written: [`request_bytes`], key
/// copy, value, the value log's record and the value's
/// write-through copy. `None` on overflow.
pub(crate) fn kv_write_bytes(key: usize, value: usize) -> Option<u64> {
    let total = std::mem::size_of::<ShardReq>()
        .checked_add(key)?
        .checked_add(value)?
        .checked_add(skeg_core::record::checked_padded_record_size(key, value)?)?
        .checked_add(value)?;
    u64::try_from(total).ok()
}

/// What a converted tombstone holds while written: [`request_bytes`], the
/// request's name, its WAL record, the key and record of the blob it
/// reclaims.
pub(crate) fn tombstone_write_bytes(name: &str) -> Option<u64> {
    let key = blob_key_len(name)?;
    let total = std::mem::size_of::<ShardReq>()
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
    ShardError::InvalidRequest(
        "a converted write's credit is not the destination's authority's".to_owned(),
    )
}

/// A shard's answer to a request that answers `Done`, and only that.
#[cfg(test)]
fn done(resp: ShardResp) -> Result<(), ShardError> {
    match resp {
        ShardResp::Done => Ok(()),
        ShardResp::Err(e) => Err(ShardError::Storage(e)),
        ShardResp::Refused(e) => Err(e),
        _ => Err(ShardError::Unavailable),
    }
}

fn not_converting() -> ShardError {
    ShardError::InvalidRequest("only a store opened for its conversion takes this".to_owned())
}

impl ShardSet {
    /// Write `value` at `key` as the source held it, reserved namespace
    /// included. `credit` covers [`kv_write_bytes`] and is held by the write
    /// until the shard is done with it. `key` is moved into the request, so
    /// nothing of the record stays with the caller past the credit.
    ///
    /// # Errors
    /// Store not opened for conversion, credit short or of another
    /// authority, or the write's error.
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
        let req = ShardReq::Held {
            req: Box::new(ShardReq::SetConverted(key, value)),
            credit,
        };
        let answered = self.call(shard, req).await;
        crate::gate_at!(
            crate::failpoint::PlacementFailpoint::ConvertedRecordAcked,
            ""
        );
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
        self.inner
            .memory
            .try_reserve(bytes)
            .expect("a test's credit")
    }

    /// Drop `name` on one shard only, as a partial failure would: a
    /// destination for a test of its verification.
    #[cfg(test)]
    pub(crate) async fn drop_index_on(&self, shard: usize, name: &str) -> Result<(), ShardError> {
        let req = ShardReq::VindexDrop {
            name: name.to_owned(),
            tenant: 0,
            credit: super::DropCredit::Fragment,
            require_present: true,
        };
        done(self.call(shard, req).await?)
    }

    /// Write a row on `shard`, wherever its id routes: a destination that
    /// placed it wrong, for a test of its verification.
    #[cfg(test)]
    pub(crate) async fn vset_converted_on(
        &self,
        shard: usize,
        name: &str,
        id: u64,
        vector: Vec<f32>,
        version: Option<u64>,
        payload: Option<Bytes>,
    ) -> Result<(), ShardError> {
        let req = ShardReq::Vset {
            name: name.to_owned(),
            id,
            vector,
            tenant: 0,
            limit: None,
            disk_limit: None,
            effect: crate::quota::QuotaEffect::Insert,
            version,
            payload,
        };
        let req = ShardReq::Held {
            req: Box::new(req),
            credit: self.test_credit(1 << 20),
        };
        done(self.call(shard, req).await?)
    }

    /// Write a record on `shard`, wherever its key routes.
    #[cfg(test)]
    pub(crate) async fn set_converted_on(
        &self,
        shard: usize,
        key: Bytes,
        value: Bytes,
    ) -> Result<(), ShardError> {
        let req = ShardReq::Held {
            req: Box::new(ShardReq::SetConverted(key, value)),
            credit: self.test_credit(1 << 20),
        };
        done(self.call(shard, req).await?)
    }

    /// Delete a record on `shard`, wherever its key routes.
    #[cfg(test)]
    pub(crate) async fn del_converted_on(
        &self,
        shard: usize,
        key: Bytes,
    ) -> Result<(), ShardError> {
        let req = ShardReq::Held {
            req: Box::new(ShardReq::Del(key, skeg_core::Durability::Kernel)),
            credit: self.test_credit(1 << 20),
        };
        match self.call(shard, req).await? {
            ShardResp::Existed(true) => Ok(()),
            ShardResp::Existed(false) => Err(ShardError::InvalidRequest("no such key".to_owned())),
            other => done(other),
        }
    }

    /// Create a durable disk index on one shard only, under `generation`: a
    /// destination whose shards disagree, for a test of its verification.
    #[cfg(test)]
    pub(crate) async fn create_index_on(
        &self,
        shard: usize,
        name: &str,
        dim: usize,
        kind: u8,
        generation: u128,
    ) -> Result<(), ShardError> {
        let kind = skeg_vector::QuantKind::from_wire(kind)
            .ok_or_else(|| ShardError::InvalidRequest(format!("unknown kind {kind}")))?;
        let req = ShardReq::VindexCreate {
            name: name.to_owned(),
            dim,
            kind,
            disk: true,
            persistence: Persistence::Durable,
            l_search: super::VAMANA_L_SEARCH,
            generation: IndexGeneration::new(generation),
            contract: None,
        };
        done(self.call(shard, req).await?)
    }

    /// Create a disk index under the source's generation (with `l_search`
    /// when the source recorded one): a current index carried, not a new
    /// incarnation. Zero is no generation.
    ///
    /// # Errors
    /// Store not opened for conversion, zero generation, or the create's
    /// error.
    pub(crate) async fn vindex_create_converted(
        &self,
        scoped: &str,
        dim: u32,
        kind: u8,
        generation: u128,
        l_search: Option<u32>,
        contract: Option<skeg_vector::contract::IndexContract>,
    ) -> Result<(), ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        if generation == 0 {
            return Err(ShardError::InvalidRequest(
                "a carried index's generation is never zero".to_owned(),
            ));
        }
        self.vindex_create_of(
            scoped,
            dim,
            kind,
            1,
            Persistence::Durable,
            l_search.or(contract.map(|c| c.search.l)),
            Some(IndexGeneration::new(generation)),
            contract,
        )
        .await
    }

    /// Write a row of a carried current index at the source's version,
    /// payload under that version's key; with `None`, a legacy row at the
    /// version the shard gives. `credit` covers [`row_write_bytes`] and is
    /// held by the write until the shard is done with it, whether it
    /// succeeds, fails or is abandoned.
    ///
    /// # Errors
    /// Store not opened for conversion, credit short, or the write's error.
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
        // A test's hold: the write waits here, its credit with it.
        #[cfg(test)]
        hold::wait(name).await;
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
        let req = ShardReq::Held {
            req: Box::new(req),
            credit,
        };
        match self
            .call(shard_for(&id.to_le_bytes(), self.inner.n), req)
            .await?
        {
            ShardResp::Done => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Write a tombstone of a carried current index at the source's version,
    /// whether or not a row of the id is held. `credit` covers
    /// [`tombstone_write_bytes`], held as in [`Self::vset_converted`].
    ///
    /// # Errors
    /// Store not opened for conversion, credit short, or the delete's error.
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
        let req = ShardReq::Held {
            req: Box::new(req),
            credit,
        };
        match self
            .call(shard_for(&id.to_le_bytes(), self.inner.n), req)
            .await?
        {
            ShardResp::Existed(_) => Ok(()),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// One window of `shard`'s enumeration from `cursor`: at most `records`
    /// records holding at most `bytes` between them.
    ///
    /// # Errors
    /// Store not opened for conversion, or the shard's error.
    ///
    /// `credit` covers the request ([`request_bytes`]) and the window's
    /// records ([`window_bytes`]), and goes with the request, never with a
    /// caller's future that may be gone first. The request's part stays with
    /// the worker until it has reaped the request's task; the records' part
    /// goes into the answer, so the window and its credit go together, when
    /// the caller drops the window or the shard one nobody waits for.
    pub(crate) async fn contents_window(
        &self,
        shard: usize,
        cursor: Cursor,
        records: usize,
        bytes: usize,
        credit: crate::memory::MemoryReservation,
    ) -> Result<Window, ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        let mut credit = credit;
        let task = credit.split(request_bytes()).ok_or_else(|| {
            ShardError::Storage("a window's credit short of its request".to_owned())
        })?;
        let req = ShardReq::Held {
            req: Box::new(ShardReq::ContentsWindow {
                cursor,
                records,
                bytes,
                credit,
            }),
            credit: task,
        };
        match self.call(shard, req).await? {
            ShardResp::Window(w) => Ok(*w),
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// A row of the destination read back: `credit` covers the request
    /// ([`request_bytes`]) and the vector the answer holds, and goes as a
    /// window's does.
    ///
    /// # Errors
    /// Store not opened for conversion, credit short, or the shard's error.
    #[cfg(test)]
    pub(crate) async fn vget_answered(
        &self,
        name: &str,
        id: u64,
        credit: crate::memory::MemoryReservation,
    ) -> Result<ReadBack<Option<Vec<f32>>>, ShardError> {
        let shard = {
            let placement = self.placement_shared(name).await?;
            self.point_shard_at(&placement, name, id)
        };
        let a = self
            .answered(
                shard,
                ShardReq::Vget {
                    name: name.to_owned(),
                    id,
                },
                credit,
            )
            .await?;
        match a.resp {
            ShardResp::Vector(value) => Ok(ReadBack {
                value,
                _credit: a._credit,
            }),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Row `id` of index `name` read back from the shard its id routes to,
    /// live or not, credited as [`Self::vget_answered`]: `None` when that
    /// shard declares no such index.
    ///
    /// # Errors
    /// As [`Self::vget_answered`].
    pub(crate) async fn row_answered(
        &self,
        name: &str,
        id: u64,
        credit: crate::memory::MemoryReservation,
    ) -> Result<ReadBack<Option<Box<RowRead>>>, ShardError> {
        let a = self
            .answered(
                shard_for(&id.to_le_bytes(), self.inner.n),
                ShardReq::RowRead {
                    name: name.to_owned(),
                    id,
                },
                credit,
            )
            .await?;
        match a.resp {
            ShardResp::RowRead(value) => Ok(ReadBack {
                value,
                _credit: a._credit,
            }),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// A KV record of the destination read back, credited as
    /// [`Self::vget_answered`].
    ///
    /// # Errors
    /// As [`Self::vget_answered`].
    pub(crate) async fn get_answered(
        &self,
        key: &[u8],
        credit: crate::memory::MemoryReservation,
    ) -> Result<ReadBack<Option<Bytes>>, ShardError> {
        let a = self
            .answered(
                shard_for(key, self.inner.n),
                ShardReq::Get(Bytes::copy_from_slice(key), 0),
                credit,
            )
            .await?;
        match a.resp {
            ShardResp::Value(value) => Ok(ReadBack {
                value,
                _credit: a._credit,
            }),
            _ => Err(ShardError::Unavailable),
        }
    }

    async fn answered(
        &self,
        shard: usize,
        req: ShardReq,
        credit: crate::memory::MemoryReservation,
    ) -> Result<Answered, ShardError> {
        if !self.inner.converting {
            return Err(not_converting());
        }
        let mut credit = credit;
        let task = credit.split(request_bytes()).ok_or_else(|| {
            ShardError::Storage("a read's credit short of its request".to_owned())
        })?;
        let req = ShardReq::Held {
            req: Box::new(ShardReq::Answered {
                req: Box::new(req),
                credit,
            }),
            credit: task,
        };
        match self.call(shard, req).await? {
            ShardResp::Answered(a) => match a.resp {
                ShardResp::Err(e) => Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => Err(e),
                _ => Ok(*a),
            },
            ShardResp::Err(e) => Err(ShardError::Storage(e)),
            ShardResp::Refused(e) => Err(e),
            _ => Err(ShardError::Unavailable),
        }
    }

    /// Everything every shard holds, by shard.
    ///
    /// # Errors
    /// Store not opened for conversion, or a shard's error.
    #[cfg(test)]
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
        && b.generation
            .is_some_and(|g| cx.provenance.lock().certifies(b.name, g.get()))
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
        Err(e) => match super::memory_refused(&e) {
            Some(why) => ShardResp::Refused(ShardError::Admission(
                crate::admission::AdmissionError::MemoryAtWrite(why),
            )),
            None => ShardResp::Err(e.to_string()),
        },
    }
}

/// The answer a test puts in place of the rest of a shard's enumeration,
/// after `k` of its records.
#[cfg(any(test, feature = "failpoints"))]
fn enumeration_fault(dir: &std::path::Path, k: usize) -> Option<ShardResp> {
    use crate::failpoint::WriteFailpoint::{
        VerifyEnumerationError, VerifyEnumerationInterrupted, VerifyEnumerationRefused,
    };
    let key = format!("{}:{k}", dir.display());
    crate::fp_at!(
        VerifyEnumerationError,
        &key,
        Some(ShardResp::Err(
            "failpoint: the enumeration's read failed".to_owned()
        ))
    );
    crate::fp_at!(
        VerifyEnumerationRefused,
        &key,
        Some(ShardResp::Refused(ShardError::Admission(
            crate::admission::AdmissionError::MemoryAtWrite(
                crate::memory::MemoryRejected::NoHeadroom {
                    reserved: 0,
                    requested: 1,
                    usable: 0
                }
            )
        )))
    );
    crate::fp_at!(
        VerifyEnumerationInterrupted,
        &key,
        Some(ShardResp::Refused(ShardError::Unavailable))
    );
    None
}

#[cfg(not(any(test, feature = "failpoints")))]
fn enumeration_fault(_: &std::path::Path, _: usize) -> Option<ShardResp> {
    None
}

/// Row `id` of `name` as this shard holds it: the index as declared here,
/// never loaded or created by the read.
pub(super) async fn on_row_read(cx: WorkerCx<'_>, name: String, id: u64) -> ShardResp {
    let Some(entry) = super::vindex_entry(cx.vindexes, &name) else {
        return ShardResp::RowRead(None);
    };
    let (vector, version, generation) = {
        let g = entry.read();
        match g.backend.get(id) {
            Ok(vector) => (vector, g.backend.version_of(id).get(), g.generation),
            Err(e) => return ShardResp::Err(format!("reading a row back: {e}")),
        }
    };
    drop(entry);
    let payload = match vector {
        Some(_) => match read_payload_blob(
            cx.vlog,
            BlobScope {
                tenant: unscope_key(&name).0,
                generation,
                name: &name,
            },
            id,
            version,
        )
        .await
        {
            Ok(p) => p,
            Err(e) => return ShardResp::Err(e.to_string()),
        },
        None => None,
    };
    ShardResp::RowRead(Some(Box::new(RowRead {
        vector,
        version,
        generation: generation.get(),
        payload,
    })))
}

/// The first index after `after` by name, with its generation.
fn index_after(cx: &WorkerCx<'_>, after: Option<&str>) -> Option<(String, u128)> {
    let vs = cx.vindexes.read();
    vs.iter()
        .filter(|(name, _)| after.is_none_or(|a| name.as_str() > a))
        .min_by(|a, b| a.0.cmp(b.0))
        .map(|(name, arc)| (name.clone(), arc.read().generation.get()))
}

fn changed(what: &str) -> ShardResp {
    ShardResp::Err(format!(
        "the destination changed during its verification: {what}"
    ))
}

/// One window of the shard's enumeration from `cursor`: records in the
/// walk's order while the window holds fewer than `records` and their held
/// bytes stay within `bytes`; then where to resume, the walk's end, or the
/// size of a record no window of these bytes can hold. Nothing is held
/// beyond the window: declarations are found by name, rows and keys by
/// their walks' positions.
pub(super) async fn on_contents_window(
    cx: WorkerCx<'_>,
    cursor: Cursor,
    records: usize,
    bytes: usize,
    credit: crate::memory::MemoryReservation,
) -> ShardResp {
    let dir = cx.dir;
    // The records are built inside their window: whatever way this returns,
    // the window drops them before its credit.
    let mut w = Window {
        records: Vec::with_capacity(records),
        next: Next::End,
        _credit: credit,
    };
    let mut held = 0usize;
    let Cursor {
        mut phase,
        mut emitted,
    } = cursor;
    loop {
        if w.records.len() >= records {
            return answer(w, Next::More(Cursor { phase, emitted }));
        }
        match phase.clone() {
            Phase::Indexes { after } => {
                let Some((name, generation)) = index_after(&cx, after.as_deref()) else {
                    phase = match index_after(&cx, None) {
                        Some((index, _)) => Phase::Rows {
                            index,
                            at: 0,
                            shape: None,
                        },
                        None => Phase::Keys {
                            at: skeg_core::vlog::KeyCursor::START,
                            revision: None,
                        },
                    };
                    continue;
                };
                let record = Record::Index {
                    name: name.clone(),
                    generation,
                };
                if held.saturating_add(record.heap_bytes()) > bytes {
                    let next = if w.records.is_empty() {
                        Next::Oversize(record.heap_bytes() as u64)
                    } else {
                        Next::More(Cursor { phase, emitted })
                    };
                    return answer(w, next);
                }
                if let Some(r) = enumeration_fault(dir, emitted) {
                    return r;
                }
                emitted += 1;
                held += record.heap_bytes();
                w.records.push(record);
                phase = Phase::Indexes { after: Some(name) };
            }
            Phase::Rows { index, at, shape } => {
                let Some(entry) = super::vindex_entry(cx.vindexes, &index) else {
                    return changed("an index went away");
                };
                let mut batch = Vec::with_capacity(records - w.records.len());
                let (window, generation) = {
                    let g = entry.read();
                    (
                        g.backend
                            .live_window(at, records - w.records.len(), &mut batch),
                        g.generation,
                    )
                };
                drop(entry);
                if shape.is_some_and(|s| s != window.shape) {
                    return changed("an index's rows");
                }
                let scope = BlobScope {
                    tenant: unscope_key(&index).0,
                    generation,
                    name: &index,
                };
                for (position, id, version) in batch {
                    let payload = match read_payload_blob(cx.vlog, scope, id, version.get()).await {
                        Ok(p) => p,
                        Err(e) => return ShardResp::Err(e.to_string()),
                    };
                    let record = Record::Row {
                        index: index.clone(),
                        id,
                        version: version.get(),
                        payload,
                    };
                    if held.saturating_add(record.heap_bytes()) > bytes {
                        // The row is taken again from its own position.
                        let next = if w.records.is_empty() {
                            Next::Oversize(record.heap_bytes() as u64)
                        } else {
                            Next::More(Cursor {
                                phase: Phase::Rows {
                                    index: index.clone(),
                                    at: position,
                                    shape: Some(window.shape),
                                },
                                emitted,
                            })
                        };
                        return answer(w, next);
                    }
                    if let Some(r) = enumeration_fault(dir, emitted) {
                        return r;
                    }
                    emitted += 1;
                    held += record.heap_bytes();
                    w.records.push(record);
                }
                phase = if window.next < window.len {
                    Phase::Rows {
                        index,
                        at: window.next,
                        shape: Some(window.shape),
                    }
                } else {
                    match index_after(&cx, Some(&index)) {
                        Some((index, _)) => Phase::Rows {
                            index,
                            at: 0,
                            shape: None,
                        },
                        None => Phase::Keys {
                            at: skeg_core::vlog::KeyCursor::START,
                            revision: None,
                        },
                    }
                };
            }
            Phase::Keys { at, revision } => {
                let start = w.records.len();
                // The keys within what is left of the window, their records
                // read in chunks of the window's bytes.
                let window =
                    match cx
                        .vlog
                        .key_window(at, records - start, bytes - held, bytes, |k| {
                            w.records.push(Record::Key(Bytes::copy_from_slice(k)))
                        }) {
                        Ok(window) => window,
                        Err(e) => return ShardResp::Err(e.to_string()),
                    };
                if revision.is_some_and(|r| r != window.revision) {
                    return changed("its keys");
                }
                for k in emitted..emitted + (w.records.len() - start) {
                    if let Some(r) = enumeration_fault(dir, k) {
                        return r;
                    }
                }
                emitted += w.records.len() - start;
                held += w.records[start..]
                    .iter()
                    .map(Record::heap_bytes)
                    .sum::<usize>();
                let Some(resume) = window.next else {
                    // After the last record, before the answer that ends the walk.
                    if let Some(r) = enumeration_fault(dir, emitted) {
                        return r;
                    }
                    return answer(w, Next::End);
                };
                phase = Phase::Keys {
                    at: resume,
                    revision: Some(window.revision),
                };
                if let Some(need) = window.need {
                    // Not one more key, or the read of its record, fits what
                    // is left of the window.
                    let next = if w.records.is_empty() {
                        Next::Oversize(need as u64)
                    } else {
                        Next::More(Cursor { phase, emitted })
                    };
                    return answer(w, next);
                }
            }
        }
    }
}

/// The answer of a window: where the walk resumes, the records and their
/// credit with it.
fn answer(mut w: Window, next: Next) -> ShardResp {
    w.next = next;
    ShardResp::Window(Box::new(w))
}

#[cfg(test)]
pub(super) async fn on_contents(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vlog, vindexes, .. } = cx;
    // Whole shard in memory: enough to verify a conversion.
    let mut keys = vlog.keys();
    keys.sort_unstable();
    type Rows = Vec<(u64, u64)>;
    let indexes: Vec<(String, u128, crate::shard::IndexGeneration, Rows)> = {
        let vs = vindexes.read();
        vs.iter()
            .map(|(name, arc)| {
                let g = arc.read();
                let mut rows: Vec<(u64, u64)> = g
                    .backend
                    .live_ids_with_versions()
                    .into_iter()
                    .map(|(id, v)| (id, v.get()))
                    .collect();
                rows.sort_unstable();
                (name.clone(), g.generation.get(), g.generation, rows)
            })
            .collect()
    };
    let mut out = ShardContents {
        keys,
        indexes: Vec::with_capacity(indexes.len()),
    };
    for (name, generation_bits, generation, rows) in indexes {
        let scope = BlobScope {
            tenant: unscope_key(&name).0,
            generation,
            name: &name,
        };
        let mut read = Vec::with_capacity(rows.len());
        for (id, version) in rows {
            match read_payload_blob(vlog, scope, id, version).await {
                Ok(p) => read.push((id, version, p)),
                Err(e) => return ShardResp::Err(e.to_string()),
            }
        }
        out.indexes.push(IndexContents {
            name: name.clone(),
            generation: generation_bits,
            rows: read,
        });
    }
    out.indexes.sort_by(|a, b| a.name.cmp(&b.name));
    ShardResp::Contents(Box::new(out))
}

/// Converted row writes held by a test, by index name: a held write waits in
/// [`ShardSet::vset_converted`] with its credit until the test releases it.
/// Nothing is held for a name not armed.
#[cfg(test)]
pub(crate) mod hold {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Held {
        gate: tokio::sync::Semaphore,
        waiting: AtomicUsize,
        /// Writes let through before the hold starts, and those let so far.
        after: usize,
        passed: AtomicUsize,
    }

    static HELD: std::sync::Mutex<Option<HashMap<String, Arc<Held>>>> = std::sync::Mutex::new(None);

    fn get(name: &str) -> Option<Arc<Held>> {
        HELD.lock()
            .unwrap()
            .as_ref()
            .and_then(|m| m.get(name).cloned())
    }

    /// Hold every converted row write of `name` from now on.
    pub(crate) fn arm(name: &str) {
        arm_after(name, 0);
    }

    /// Let the next `after` converted row writes of `name` through, then
    /// hold every one after them.
    pub(crate) fn arm_after(name: &str, after: usize) {
        let held = Arc::new(Held {
            gate: tokio::sync::Semaphore::new(0),
            waiting: AtomicUsize::new(0),
            after,
            passed: AtomicUsize::new(0),
        });
        HELD.lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(name.to_owned(), held);
    }

    /// Writes of `name` let through before the hold.
    pub(crate) fn passed(name: &str) -> usize {
        get(name).map_or(0, |h| h.passed.load(Ordering::Acquire))
    }

    /// Writes of `name` waiting now.
    pub(crate) fn waiting(name: &str) -> usize {
        get(name).map_or(0, |h| h.waiting.load(Ordering::Acquire))
    }

    /// Let every write of `name`, waiting or to come, through.
    pub(crate) fn release(name: &str) {
        if let Some(h) = HELD.lock().unwrap().as_mut().and_then(|m| m.remove(name)) {
            h.gate.close();
        }
    }

    pub(crate) async fn wait(name: &str) {
        if let Some(h) = get(name) {
            if h.passed
                .try_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                    (p < h.after).then_some(p + 1)
                })
                .is_ok()
            {
                return;
            }
            h.waiting.fetch_add(1, Ordering::AcqRel);
            // Closed on release: the acquire returns an error, the write goes on.
            let _ = h.gate.acquire().await;
            h.waiting.fetch_sub(1, Ordering::AcqRel);
        }
    }
}
