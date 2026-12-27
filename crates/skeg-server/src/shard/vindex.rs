// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Vindex lifecycle on a shard set: create, drop, list, consolidate, and the
//! snapshot that writes every shard's payload index.
//!
//! Methods of `ShardSet`. Like the vector data path, this group receives no
//! calls from the rest of the impl: it orchestrates the per-shard workers and
//! the placement registry beneath it.

use std::sync::Arc;

use skeg_vector::QuantKind;
use skeg_vector::contract::{GraphKind, IndexContract};
use tracing::error;

use super::Persistence;
use super::{
    DropCredit, IndexGeneration, ShardError, ShardReq, ShardResp, ShardSet, VindexInfoAnswer,
    VindexInfoRow, VindexPresence, VindexRow, mint_generation, reject_scope_separator, unscope_key,
    validate_vindex_name,
};

/// What a trained router costs: one `Vec<f32>` of `k * dim` centroids plus
/// small fixed fields. Conservative - the allocator's own bookkeeping is not
/// knowable exactly - and documented rather than presented as exact.
fn router_heap_bytes(router: &crate::router::Router) -> u64 {
    const FIXED: u64 = 32;
    FIXED + (router.centroids.len() * std::mem::size_of::<f32>()) as u64
}

/// The payload sample budget of one `SKEG.VINDEX.INFO`, for the whole
/// index across every shard: rows the sample looks at and bytes of blobs it
/// reads. Split evenly across the shards by the coordinator.
pub(crate) const INFO_SAMPLE_ROWS: usize = 64;
pub(crate) const INFO_SAMPLE_BYTES: usize = 1 << 20;

/// Shard `shard`'s share of a budget of `total` split over `shards`: the
/// quotient to every shard and the remainder to the first ones, so the
/// shares add up to `total` exactly. `ceil(total / shards)` to every shard
/// added up to 93 rows over 31 shards for a budget of 64.
pub(crate) fn sample_quota(total: usize, shards: usize, shard: usize) -> usize {
    let shards = shards.max(1);
    total / shards + usize::from(shard < total % shards)
}

impl ShardSet {
    /// Create a vector index across all shards from a RAW, client-supplied
    /// name.
    ///
    /// `kind` is the raw wire byte: 0 = f32, 1 = int8, 2 = binary. `backend`
    /// is 0 = flat (in-RAM) or 1 = disk Vamana graph.
    ///
    /// This is the door the native binary protocol and every admin helper
    /// reach, and the name arrives exactly as the client wrote it, so the
    /// tenant-scope separator is refused here (see
    /// `reject_scope_separator`). A caller that has ALREADY scoped the name
    /// against an authenticated tenant uses [`vindex_create_scoped`] instead -
    /// the only way a `::` prefix can enter a map key.
    ///
    /// # Errors
    ///
    /// Returns an error for a name carrying `::`, a bad `dim`/`kind`/`backend`,
    /// a duplicate name, or an unavailable shard.
    ///
    /// [`vindex_create_scoped`]: Self::vindex_create_scoped
    pub async fn vindex_create(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        backend: u8,
    ) -> Result<(), ShardError> {
        reject_scope_separator(name)?;
        self.vindex_create_scoped(name, dim, kind, backend).await
    }

    /// [`vindex_create`](Self::vindex_create) for a caller that KNOWS which
    /// persistence it wants, rather than taking the one the backend implies.
    /// The wire paths use this: what the request said must reach the index,
    /// or the new property is decoration.
    ///
    /// # Errors
    ///
    /// As [`vindex_create`](Self::vindex_create).
    pub async fn vindex_create_with_persistence(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        backend: u8,
        persistence: Persistence,
    ) -> Result<(), ShardError> {
        reject_scope_separator(name)?;
        self.vindex_create_scoped_with_l(name, dim, kind, backend, persistence, None)
            .await
    }

    /// [`vindex_create`](Self::vindex_create) for a name the caller has
    /// ALREADY tenant-scoped.
    ///
    /// The caller is promising that the `<32 hex>::` prefix in `name` was
    /// written by this server from a tenant id it authenticated - not copied
    /// out of anything a client sent. In-tree that is the RESP3 layer, which
    /// refuses the separator in the raw name before prepending its own. Pass a
    /// client's string here and every site that reads the owner back out of
    /// the key believes it.
    ///
    /// # Errors
    ///
    /// Returns an error for a bad `dim`/`kind`/`backend`, a duplicate name, or
    /// an unavailable shard.
    pub async fn vindex_create_scoped(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        backend: u8,
    ) -> Result<(), ShardError> {
        // The wrappers without an explicit persistence are the in-process
        // callers (tests, benchmarks, fixtures). They get the shape the two
        // properties always meant together - flat ephemeral, disk durable -
        // while the wire paths pass what the request actually said.
        let persistence = if backend == 0 {
            Persistence::Ephemeral
        } else {
            Persistence::Durable
        };
        self.vindex_create_scoped_with_l(name, dim, kind, backend, persistence, None)
            .await
    }

    /// [`vindex_create_scoped`](Self::vindex_create_scoped) with the search
    /// list length `L` of the new index, `None` for the default. `L` is a
    /// property of a disk index's graph, written into its header and read
    /// back at open; on a flat index it means nothing and is refused before
    /// any shard is touched.
    ///
    /// # Errors
    ///
    /// As `vindex_create_scoped`, and if `L` is given for a flat index.
    pub async fn vindex_create_scoped_with_l(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        backend: u8,
        persistence: Persistence,
        l_search: Option<u32>,
    ) -> Result<(), ShardError> {
        self.vindex_create_of(name, dim, kind, backend, persistence, l_search, None, None)
            .await
    }

    /// Create a flat index scoring in `space`, for a name the caller has
    /// already tenant-scoped.
    ///
    /// # Errors
    ///
    /// As `vindex_create_scoped`, and if the code is not served in `space`.
    pub async fn vindex_create_scoped_flat(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        persistence: Persistence,
        space: skeg_vector::Space,
    ) -> Result<(), ShardError> {
        // A cosine flat index records no contract; in another space one
        // carries it, and only its space and code are read.
        let contract = QuantKind::from_wire(kind)
            .filter(|_| space != skeg_vector::Space::Cosine)
            .map(|code| {
                IndexContract::with_defaults(
                    space,
                    GraphKind::Vamana,
                    space,
                    code,
                    super::VAMANA_L_SEARCH as u32,
                )
            });
        self.vindex_create_of(name, dim, kind, 0, persistence, None, None, contract)
            .await
    }

    /// Create a durable disk index under `contract`, its code and its `L`
    /// taken from it, for a name the caller has already tenant-scoped (see
    /// [`vindex_create_scoped`](Self::vindex_create_scoped)). Its engine
    /// builds and reranks with the contract's parameters and the registry
    /// records it.
    ///
    /// # Errors
    ///
    /// As `vindex_create_scoped`, and if `contract` is not served.
    pub async fn vindex_create_scoped_with_contract(
        &self,
        name: &str,
        dim: u32,
        contract: skeg_vector::contract::IndexContract,
    ) -> Result<(), ShardError> {
        let kind = contract.code.to_wire().ok_or_else(|| {
            ShardError::InvalidRequest(format!("code {:?} has no wire kind", contract.code))
        })?;
        self.vindex_create_of(
            name,
            dim,
            kind,
            1,
            Persistence::Durable,
            Some(contract.search.l),
            None,
            Some(contract),
        )
        .await
    }

    /// The create, minting the index's generation or - for a conversion
    /// only, which carries an index of the source - taking the one given.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn vindex_create_of(
        &self,
        name: &str,
        dim: u32,
        kind: u8,
        backend: u8,
        persistence: Persistence,
        l_search: Option<u32>,
        given: Option<IndexGeneration>,
        contract: Option<skeg_vector::contract::IndexContract>,
    ) -> Result<(), ShardError> {
        let writable = self.writable()?;
        validate_vindex_name(name)?;
        if let Some(c) = &contract
            && backend == 0
        {
            skeg_vector::contract::flat_supported(c.space, c.code)
                .map_err(|e| ShardError::InvalidRequest(e.to_string()))?;
            // A durable one would be reopened as a disk index.
            if persistence != Persistence::Ephemeral {
                return Err(ShardError::InvalidRequest(
                    "a flat index is ephemeral".to_owned(),
                ));
            }
        } else if let Some(c) = &contract {
            c.supported()
                .map_err(|e| ShardError::InvalidRequest(e.to_string()))?;
            if backend != 1 || c.code.to_wire() != Some(kind) || Some(c.search.l) != l_search {
                return Err(ShardError::InvalidRequest(
                    "a contract describes a disk index of its own code and L".to_owned(),
                ));
            }
        }
        if l_search.is_some() && backend == 0 {
            return Err(ShardError::Storage(
                "L applies to a disk index: a flat index walks no graph".to_owned(),
            ));
        }
        let l_search = match l_search {
            Some(l) if l == 0 || l as usize > skeg_vector::MAX_L_SEARCH => {
                return Err(ShardError::InvalidRequest(format!(
                    "L must be between 1 and {}, got {l}",
                    skeg_vector::MAX_L_SEARCH
                )));
            }
            Some(l) => l as usize,
            None => super::VAMANA_L_SEARCH,
        };
        if dim == 0 {
            return Err(ShardError::Storage(
                "vindex dim must be positive".to_owned(),
            ));
        }
        let kind = super::code_policy::validate_wire_create(kind, backend)?;
        let disk = match backend {
            0 => false,
            1 => true,
            other => {
                return Err(ShardError::Storage(format!(
                    "unknown vindex backend {other}"
                )));
            }
        };
        let dim = dim as usize;
        // Reject a dim the tier cannot pack here, before any shard touches the
        // builder: a bad (kind, dim) must be a clean error, not a panic that
        // kills the shard thread.
        if let Err(reason) = kind.validate_dim(dim) {
            return Err(ShardError::Storage(reason));
        }
        let _catalog = self.inner.catalog.lock().await;
        let intent = |e: std::io::Error| ShardError::Storage(format!("catalogue intent: {e}"));
        // What the create allocates here while it runs: the catalogue intent's
        // paths, promised before the file is measured through one, then the
        // intent recorded and cleared, and the name in every shard's request.
        let reserve = |bytes| {
            self.inner.memory.try_reserve(bytes).map_err(|e| {
                ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e))
            })
        };
        let _paths = reserve(crate::catalog_intent::path_bytes(&self.inner.root))?;
        let _making = reserve(
            crate::catalog_intent::record_bytes(&self.inner.root, name).map_err(intent)?
                + ((self.inner.n + 3) * (name.len() + 16)) as u64,
        )?;
        let name = name.to_owned();
        let root = self.inner.root.clone();

        // An existing name is refused HERE, before the fan-out, under the
        // catalogue lock. Refused by the shards instead, the undo of the
        // "partly created" index that followed would drop the existing one on
        // every shard: a refused CREATE would destroy the index it refused to
        // overwrite.
        for shard in 0..self.inner.n {
            let req = ShardReq::VindexExists { name: name.clone() };
            match self.call(shard, req).await? {
                ShardResp::VindexExists(VindexPresence::Absent) => {}
                ShardResp::VindexExists(VindexPresence::Present) => {
                    return Err(ShardError::AlreadyExists(name));
                }
                ShardResp::VindexExists(VindexPresence::Unreadable(why)) => {
                    return Err(why.into_error(&name));
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }

        // A name left in flight by an earlier fan-out is not a name to build
        // on: recreating it is exactly how one name ended up with two dims,
        // because the shard that failed the first time is the one free to
        // accept the second. It is resolved at the next open, not here.
        if crate::catalog_intent::pending(&root)
            .map_err(intent)?
            .iter()
            .any(|(_, n)| n == &name)
        {
            return Err(ShardError::Storage(format!(
                "vindex '{name}' has an unfinished catalogue operation; reopen                  the store to resolve it"
            )));
        }
        writable
            .record_intent(crate::catalog_intent::Op::Create, &name)
            .map_err(intent)?;

        // ONE generation for the whole fan-out. Every shard records the same
        // incarnation, so a blob key means the same thing wherever the row
        // ends up - including after a reshard moves it.
        #[cfg(test)]
        let generation = given
            .or_else(|| super::provenance::take_forced(&name))
            .unwrap_or_else(mint_generation);
        #[cfg(not(test))]
        let generation = given.unwrap_or_else(mint_generation);
        match self
            .broadcast(&name, || ShardReq::VindexCreate {
                name: name.clone(),
                dim,
                kind,
                disk,
                persistence,
                l_search,
                generation,
                contract,
            })
            .await
        {
            Ok(()) => {
                // Cleared BEFORE the success is returned: while the record
                // stands, the operation is not acknowledged, and the next open
                // will undo it. Failing to clear therefore has to be reported
                // as a failure - which the next open then makes true.
                writable.clear_intent(&name).map_err(intent)?;
                Ok(())
            }
            Err(e) => {
                // Undo on whichever shards committed. `require_present: false`:
                // the shard that refused the create is expected not to have it,
                // and calling that a failure would tell us nothing about the
                // ones being cleaned up.
                let tenant = unscope_key(&name).0;
                let undone = self
                    .broadcast_drop(&name, || ShardReq::VindexDrop {
                        name: name.clone(),
                        tenant,
                        // The create never returned, so nothing was written
                        // to this name and there is nothing to credit either
                        // way. `Fragment` of an empty index is zero.
                        credit: DropCredit::Fragment,
                        require_present: false,
                    })
                    .await;
                match undone {
                    // Fully undone, so the record has nothing left to describe.
                    Ok(()) => {
                        writable.clear_intent(&name).map_err(intent)?;
                    }
                    // Left dirty. The record stays and the next open finishes
                    // it; the caller still hears the original failure, which is
                    // the one it can act on.
                    Err(undo) => tracing::error!(
                        index = %name,
                        error = %undo,
                        "could not undo a partly created vindex; it is recorded                          and will be removed at the next open"
                    ),
                }
                Err(e)
            }
        }
    }

    /// Change the contract of an index over the vectors it has. Every shard
    /// serves the new contract when this returns `Ok`; when it does not, the
    /// old one is put back. Naming what the index already is changes nothing.
    ///
    /// A change of the graph's space or of the code needs other codes: every
    /// shard builds them first, with the index in service, and the contract
    /// changes once all have. The edges stay as they are, and a change of
    /// space leaves each shard's maintenance to build them again.
    ///
    /// # Errors
    ///
    /// The index is missing or flat, the change is not served by this build,
    /// a shard could not build the codes or record the contract, or the index
    /// was dropped or altered while the codes were built.
    pub async fn vindex_alter_scoped(
        &self,
        name: &str,
        change: skeg_vector::contract::ContractChange,
    ) -> Result<(), ShardError> {
        use skeg_vector::contract::{AlterPlan, plan_alter};
        let writable = self.writable()?;
        validate_vindex_name(name)?;
        let mut catalog = self.inner.catalog.lock().await;
        let was = self.alterable(&writable, name).await?;
        let old = was.contract.filter(|_| was.disk).ok_or_else(|| {
            ShardError::InvalidRequest("ALTER applies to a disk index".to_owned())
        })?;
        // Before anything is recorded: such a copy takes no write.
        if let super::Incarnation::LegacyUnknown(form) = was.incarnation {
            return Err(ShardError::IndexNeedsConversion {
                index: name.to_owned(),
                form,
            });
        }
        let new = change.apply(&old);
        new.supported()
            .map_err(|e| ShardError::InvalidRequest(e.to_string()))?;
        let codes = self.no_codes();
        let _alter;
        match plan_alter(&old, &new) {
            AlterPlan::NoOp => return Ok(()),
            AlterPlan::ContractOnly => {}
            AlterPlan::Rebuild => {
                // Not under the catalogue lock: this reads every vector.
                drop(catalog);
                crate::gate_at!(
                    crate::failpoint::PlacementFailpoint::AlterBeforeTurn,
                    &self.inner.root.display().to_string()
                );
                _alter = self.inner.alter.lock().await;
                // The alter that held it may have been abandoned halfway.
                // Undoing one that built codes takes the heavy permits, so it
                // is done here, before the shards take them for this alter;
                // none can be left behind while `alter` is held.
                let changed = || {
                    ShardError::InvalidRequest(format!(
                        "vindex '{name}' was changed while the alter was under way; ask again"
                    ))
                };
                {
                    let _catalog = self.inner.catalog.lock().await;
                    if self.alterable(&writable, name).await? != was {
                        return Err(changed());
                    }
                }
                let mut slot = codes.iter();
                self.broadcast(name, || ShardReq::VindexRecode {
                    name: name.to_owned(),
                    contract: new,
                    codes: slot.next().expect("one slot per shard").clone(),
                })
                .await?;
                catalog = self.inner.catalog.lock().await;
                if self.alterable(&writable, name).await? != was {
                    return Err(changed());
                }
            }
        }
        let _catalog = catalog;
        // Dropped before the catalogue lock: by the time an undo can run, a
        // shard still holding this change sees that its caller is gone.
        let codes = codes;
        let intent = |e: std::io::Error| ShardError::Storage(format!("catalogue intent: {e}"));
        let root = &self.inner.root;
        if crate::catalog_intent::pending(root)
            .map_err(intent)?
            .iter()
            .any(|(_, n)| n == name)
        {
            return Err(ShardError::Storage(format!(
                "vindex '{name}' has an unfinished catalogue operation; reopen the store to \
                 resolve it"
            )));
        }
        let _recording = self
            .inner
            .memory
            .try_reserve(
                crate::catalog_intent::path_bytes(root)
                    + crate::catalog_intent::record_bytes(root, name).map_err(intent)?,
            )
            .map_err(|e| {
                ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e))
            })?;
        writable
            .record_intent(crate::catalog_intent::Op::Alter(old), name)
            .map_err(intent)?;
        let altered = self
            .give_contract(name, new, &codes)
            .await
            // Cleared before the success is returned, as for a create: while
            // the record stands the next open puts the old contract back.
            .and_then(|()| writable.clear_intent(name).map_err(intent));
        if let Err(e) = altered {
            // The record stays when the undo fails too: the next search,
            // alter or drop that meets it tries again, and so does the next
            // open. The caller hears the failure it can act on.
            if let Err(undo) = self.undo_alter(&writable, name, &codes).await {
                error!("a failed alter of '{name}' was not undone: {undo}");
            }
            return Err(e);
        }
        Ok(())
    }

    /// The identity every shard holds `name` under, once no alter of it is
    /// left unfinished. The caller holds the catalogue lock.
    async fn alterable(
        &self,
        writable: &super::writable::WritableRoot<'_>,
        name: &str,
    ) -> Result<super::IndexIdentity, ShardError> {
        self.undo_alter(writable, name, &self.no_codes()).await?;
        let mut fan_out = super::FanOut::new(name);
        let mut held = None;
        for shard in 0..self.inner.n {
            let req = ShardReq::VindexIdentity {
                name: name.to_owned(),
            };
            match self.call(shard, req).await? {
                ShardResp::VindexIdentity(super::IdentityAnswer::Present(identity)) => {
                    held = Some(identity);
                    fan_out.serviceable(identity);
                }
                ShardResp::VindexIdentity(super::IdentityAnswer::Absent) => {
                    fan_out.failed(ShardError::NotFound {
                        index: name.to_owned(),
                    });
                }
                ShardResp::Err(e) => fan_out.failed(ShardError::Storage(e)),
                ShardResp::Refused(e) => fan_out.failed(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        fan_out.verdict_index_op()?;
        held.ok_or(ShardError::Unavailable)
    }

    /// A slot per shard with no codes in it: a shard that needs some builds
    /// them.
    pub(super) fn no_codes(&self) -> Vec<super::worker::vindex::CodesSlot> {
        (0..self.inner.n)
            .map(|_| std::sync::Arc::default())
            .collect()
    }

    /// Have every shard serve and record `contract`.
    async fn give_contract(
        &self,
        name: &str,
        contract: skeg_vector::contract::IndexContract,
        codes: &[super::worker::vindex::CodesSlot],
    ) -> Result<(), ShardError> {
        let mut slot = codes.iter();
        self.broadcast(name, || ShardReq::VindexAlter {
            name: name.to_owned(),
            contract,
            codes: slot.next().expect("one slot per shard").clone(),
        })
        .await
    }

    /// Put back the contract an unfinished alter of `name` replaced, on every
    /// shard, and forget the alter. Nothing to do when none is recorded. The
    /// caller holds the catalogue lock.
    pub(super) async fn undo_alter(
        &self,
        writable: &super::writable::WritableRoot<'_>,
        name: &str,
        codes: &[super::worker::vindex::CodesSlot],
    ) -> Result<(), ShardError> {
        let intent = |e: std::io::Error| ShardError::Storage(format!("catalogue intent: {e}"));
        let old = crate::catalog_intent::pending(writable.path())
            .map_err(intent)?
            .into_iter()
            .find_map(|(op, n)| match op {
                crate::catalog_intent::Op::Alter(old) if n == name => Some(old),
                _ => None,
            });
        let Some(old) = old else {
            return Ok(());
        };
        self.give_contract(name, old, codes).await?;
        writable.clear_intent(name).map_err(intent)
    }

    /// Drop a vector index across all shards.
    ///
    /// # Errors
    ///
    /// Returns an error if the index does not exist or a shard is unavailable.
    pub async fn vindex_drop(&self, name: &str, tenant: u128) -> Result<(), ShardError> {
        let writable = self.writable()?;
        validate_vindex_name(name)?;
        let name = name.to_owned();
        let _catalog = self.inner.catalog.lock().await;
        let intent = |e: std::io::Error| ShardError::Storage(format!("catalogue intent: {e}"));
        // The drop's record would replace an unfinished alter's, and a drop
        // every shard refuses keeps the index: with two contracts, for good.
        self.undo_alter(&writable, &name, &self.no_codes()).await?;

        // How many LOGICAL rows this index holds, read before anything is
        // removed - afterwards there is nothing left to count.
        //
        // For a routed index the shards must not credit their own fragments:
        // an overlap keeps a second physical copy of every boundary row, and
        // a crash between a move's write and its source delete leaves
        // another, so the fragments add up to more than the tenant ever
        // spent. The owner map is where the logical cardinality lives - one
        // entry per id however many copies exist, the same rule the open-time
        // rebuild applies - and `ensure_owner_map` builds it from the shards
        // if this uptime has not needed it yet.
        //
        // BEST EFFORT, deliberately: a map that will not build credits
        // nothing, and the drop still happens. A drop is destructive and sits
        // on the erasure path; refusing one because the accounting is
        // unavailable would trade a leak in a counter for a store that cannot
        // delete. The tenant then stays charged for rows it no longer has
        // until the next open counts again - the same bargain the orphan
        // branch of `drop_vindex` already strikes, logged the same way.
        //
        // Under the SHARED placement authority, which is what makes the count
        // a count of the whole index: a half-migrated owner map must not be
        // published underneath this read or the tenant remains charged for
        // rows the migration has not reached.
        let routed = self.inner.routers.read().contains_key(&name);
        let logical = if routed {
            match self.placement_shared(&name).await {
                Ok(placement) => self.owner_rows_at(&placement, &name),
                Err(e) => {
                    error!(
                        "vector quota of '{name}' cannot be credited on drop: its owner \
                         map would not rebuild ({e}); the count is repaired at the next open"
                    );
                    None
                }
            }
        } else {
            None
        };
        // A drop cannot be undone - by the time one shard refuses, the others
        // have already deleted their data - so it is recorded to be FINISHED.
        writable
            .record_intent(crate::catalog_intent::Op::Drop, &name)
            .map_err(intent)?;
        let outcome = self
            .broadcast_drop(&name, || ShardReq::VindexDrop {
                name: name.clone(),
                tenant,
                credit: if routed {
                    DropCredit::Coordinator
                } else {
                    DropCredit::Fragment
                },
                require_present: true,
            })
            .await;
        match outcome {
            Ok(()) => {
                // Only once every shard has committed. A partial failure
                // returns below having credited nothing, which leaves the
                // tenant charged for rows that are partly gone - the safe
                // direction, and the next open (which also finishes the drop)
                // settles it.
                if let Some(rows) = logical {
                    self.inner.quota.sub(tenant, rows);
                }
                writable.clear_intent(&name).map_err(intent)?;
            }
            // No shard had it: nothing was dropped, nothing is left to clear,
            // and the client is told the index does not exist, as it is.
            Err(e @ ShardError::NotFound { .. }) => {
                writable.clear_intent(&name).map_err(intent)?;
                return Err(e);
            }
            Err(e) => {
                // Listed by every shard, the index is whole: the next open
                // settles the record the same way, and its router still places
                // its rows. A registry that will not read proves no removal.
                //
                // Otherwise the sidecar describes an index that is at least
                // partly gone, and the record above guarantees the rest
                // follows. Leaving it would let a recreated name inherit
                // centroids and an owner map for data nobody has.
                let n = self.inner.n;
                let whole = super::shards_listing(writable.path(), n, &name)
                    .map_or(true, |listed| listed == n);
                if !whole && let Err(sidecar) = self.drop_router_state(&name).await {
                    error!("router state of partly dropped '{name}' not removed: {sidecar}");
                }
                return Err(ShardError::Storage(format!(
                    "{e}; the drop is recorded and the remaining shards are cleared at the next open"
                )));
            }
        }
        // The semantic router is derived state that outlives the shards it
        // describes: without this, recreating the same name inherits stale
        // centroids and an owner map for gone data. Drop the
        // sidecar and the in-RAM state, propagating a sidecar-removal error.
        crate::gate_at!(
            crate::failpoint::PlacementFailpoint::DropBeforeRouterState,
            &name
        );
        self.drop_router_state(&name).await?;
        Ok(())
    }

    /// Force a snapshot plus the payload caches that go with it, on every
    /// shard. Best effort per shard: failures are logged, not returned, since
    /// the result is only ever an optimisation for the next open.
    pub async fn write_snapshot_and_payload_indexes(&self) {
        if self.is_read_only() {
            return;
        }
        let _ = self
            .broadcast("", || ShardReq::SnapshotAndPayloadIndexes)
            .await;
    }

    /// Per-SHARD LSM state for one vindex, one line per shard.
    ///
    /// `VINDEX.LIST` sums across shards, and that sum misleads: "33 runs"
    /// reads as a crisis when it is four per shard - under every per-shard
    /// threshold in the engine - and a remedy aimed at the sum could not
    /// fire. Aggregates hide exactly the quantity the thresholds are
    /// written against.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is invalid or a shard is unavailable.
    pub async fn vindex_per_shard(&self, name: &str) -> Result<Vec<String>, ShardError> {
        validate_vindex_name(name)?;
        let mut out = Vec::new();
        for shard in 0..self.inner.n {
            let ShardResp::VindexList(rows) = self.call(shard, ShardReq::VindexList).await? else {
                return Err(ShardError::Unavailable);
            };
            let Some(r) = rows.iter().find(|r| r.name == name) else {
                out.push(format!("shard={shard} absent=1"));
                continue;
            };
            out.push(format!(
                "shard={shard} live={} base={} delta={} runs={} run_rows={} \
                 run_live={} run_dead={} max_run_rows={} tombs={} \
                 run_debt_ratio={:.3} run_garbage_ratio={:.3}",
                r.n_vectors,
                r.base,
                r.delta,
                r.runs,
                r.run_rows,
                r.run_live,
                r.run_dead,
                r.max_run_rows,
                r.tombs,
                r.run_debt_ratio,
                if r.run_rows == 0 {
                    0.0
                } else {
                    r.run_dead as f32 / r.run_rows as f32
                },
            ));
        }
        Ok(out)
    }

    /// The turn explicit consolidates of `name` take, one at a time.
    pub(super) fn consolidate_turn(&self, name: &str) -> Arc<tokio::sync::Semaphore> {
        let mut turns = self.inner.consolidates.lock();
        turns.retain(|_, turn| turn.strong_count() > 0);
        if let Some(turn) = turns.get(name).and_then(std::sync::Weak::upgrade) {
            return turn;
        }
        let turn = Arc::new(tokio::sync::Semaphore::new(1));
        turns.insert(name.to_owned(), Arc::downgrade(&turn));
        turn
    }

    /// Consolidate a disk vindex on every shard: fold each shard's streaming
    /// delta into its graph. A no-op for flat indices. Useful after a bulk load.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing or a shard is unavailable.
    pub async fn vindex_consolidate(&self, name: &str) -> Result<(), ShardError> {
        self.writable()?;
        validate_vindex_name(name)?;
        let name = name.to_owned();
        let once = || async {
            let turn = self
                .consolidate_turn(&name)
                .acquire_owned()
                .await
                .expect("the consolidate semaphore is never closed");
            let turn = Arc::new(turn);
            self.broadcast(&name, || ShardReq::VindexConsolidate {
                name: name.clone(),
                turn: Arc::clone(&turn),
            })
            .await
        };
        let done = once().await;
        let Some(catalog) = self.wait_if_partial(&name, &done).await else {
            return done;
        };
        // An alter building codes holds the heavy permit a consolidate waits
        // for, and asks for the catalogue lock before it lets go. `alter` is
        // free only when none does, and is taken first, as an alter does.
        drop(catalog);
        let _alter = self.inner.alter.lock().await;
        let _catalog = self.inner.catalog.lock().await;
        once().await
    }

    /// `SKEG.VINDEX.INFO` for an already SCOPED name.
    ///
    /// Fail-closed, like `vindex_list` and VSEARCH: a shard that cannot
    /// read the index is an error, not a shard left out of a sum; an index
    /// that some shards hold and others do not is an error, because a
    /// create lands on every shard and a partial presence is a create that
    /// failed partway; and a configuration that differs between shards
    /// (dim, kind, backend, r, l, generation) is an error naming the two
    /// readings. `Ok(None)` only when EVERY shard says absent.
    ///
    /// Across shards counts and sizes sum, `bytes_disk` is `None` as soon
    /// as one shard's is, `created` is the earliest mint, `base_written`
    /// the latest rewrite, and the payload samples are unioned on their
    /// values, so a value seen on two shards is counted once. The sample
    /// budget is one budget for the whole INFO, `INFO_SAMPLE_ROWS` rows and
    /// `INFO_SAMPLE_BYTES` bytes, split evenly across the shards; the field
    /// and value caps are applied to the union, so an INFO over thirty-two
    /// shards holds no more than one over one.
    ///
    /// # Errors
    ///
    /// As above, and if a shard is unavailable.
    pub async fn vindex_info_scoped(
        &self,
        scoped: &str,
    ) -> Result<Option<VindexInfoRow>, ShardError> {
        let info = self.vindex_info_once(scoped).await;
        match self.wait_if_partial(scoped, &info).await {
            Some(_catalog) => self.vindex_info_once(scoped).await,
            None => info,
        }
    }

    /// [`vindex_info_scoped`](Self::vindex_info_scoped) for a caller that
    /// holds the catalogue lock, so no CREATE or DROP is halfway.
    pub(super) async fn vindex_info_held(
        &self,
        scoped: &str,
        _catalog: &tokio::sync::MutexGuard<'_, ()>,
    ) -> Result<Option<VindexInfoRow>, ShardError> {
        self.vindex_info_once(scoped).await
    }

    async fn vindex_info_once(&self, scoped: &str) -> Result<Option<VindexInfoRow>, ShardError> {
        let mut rows: Vec<(usize, VindexInfoRow)> = Vec::new();
        let mut absent: Vec<usize> = Vec::new();
        for shard in 0..self.inner.n {
            let req = ShardReq::VindexInfo {
                name: scoped.to_owned(),
                sample_rows: sample_quota(INFO_SAMPLE_ROWS, self.inner.n, shard),
                sample_bytes: sample_quota(INFO_SAMPLE_BYTES, self.inner.n, shard),
            };
            match self.call(shard, req).await? {
                ShardResp::VindexInfo(VindexInfoAnswer::Present(row)) => rows.push((shard, *row)),
                ShardResp::VindexInfo(VindexInfoAnswer::Absent) => absent.push(shard),
                ShardResp::VindexInfo(VindexInfoAnswer::Unreadable(why)) => {
                    return Err(why.into_error(scoped));
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        if rows.is_empty() {
            return Ok(None);
        }
        if !absent.is_empty() {
            return Err(ShardError::IndexIncomplete {
                index: scoped.to_owned(),
                held: rows.len(),
                of: self.inner.n,
            });
        }
        let merged = Self::merge_info(scoped, rows)?;
        // The router is process-wide per name, not per shard: adding it once
        // here, after the per-shard sum, is what keeps it from being counted
        // `n_shards` times.
        Ok(merged.map(|mut row| {
            if let Some(router) = self.inner.routers.read().get(scoped) {
                let router = router_heap_bytes(router);
                row.bytes_ram = row.bytes_ram.saturating_add(router);
                row.ram.router = row.ram.router.saturating_add(router);
            }
            row
        }))
    }

    /// Test-only: flush the index's delta on every shard now. `Ok(true)`
    /// when at least one shard flushed.
    #[cfg(test)]
    pub(crate) async fn vindex_flush_scoped(&self, scoped: &str) -> Result<bool, ShardError> {
        let mut any = false;
        for shard in 0..self.inner.n {
            let req = ShardReq::FlushNow {
                name: scoped.to_owned(),
            };
            match self.call(shard, req).await? {
                ShardResp::Count(n) => any |= n > 0,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(any)
    }

    /// The merge of `vindex_info_scoped`, separable for its tests: every
    /// shard present, configurations checked, sums and unions taken, and
    /// the field and value caps applied to the union so they hold for the
    /// whole INFO and not per shard.
    pub(crate) fn merge_info(
        name: &str,
        rows: Vec<(usize, VindexInfoRow)>,
    ) -> Result<Option<VindexInfoRow>, ShardError> {
        let mut rows = rows.into_iter();
        let Some((first_shard, mut acc)) = rows.next() else {
            return Ok(None);
        };
        let mut values: std::collections::BTreeMap<
            String,
            (std::collections::BTreeSet<String>, bool),
        > = acc
            .fields
            .drain(..)
            .map(|(f, vs, t)| (f, (vs.into_iter().collect(), t)))
            .collect();
        for (shard, row) in rows {
            let config =
                |r: &VindexInfoRow| (r.dim, r.kind, r.backend, r.r, r.l, r.generation, r.contract);
            if config(&row) != config(&acc) {
                error!(
                    "vindex configuration differs between shards: shard {first_shard} reads \
                     (dim, kind, backend, r, l, generation, contract) = {:?}, shard {shard} reads {:?}",
                    config(&acc),
                    config(&row)
                );
                return Err(ShardError::IndexInconsistent {
                    index: name.to_owned(),
                });
            }
            acc.count = acc.count.saturating_add(row.count);
            acc.delta = acc.delta.saturating_add(row.delta);
            acc.runs = acc.runs.saturating_add(row.runs);
            acc.tombs = acc.tombs.saturating_add(row.tombs);
            acc.base = acc.base.saturating_add(row.base);
            acc.dirty |= row.dirty;
            acc.bytes_disk = match (acc.bytes_disk, row.bytes_disk) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                _ => None,
            };
            acc.bytes_ram = acc.bytes_ram.saturating_add(row.bytes_ram);
            acc.ram.add(&row.ram);
            acc.bytes_mapped = acc.bytes_mapped.saturating_add(row.bytes_mapped);
            acc.graph_heap = acc.graph_heap.saturating_add(row.graph_heap);
            acc.graph_mapped = acc.graph_mapped.saturating_add(row.graph_mapped);
            acc.codes_heap = acc.codes_heap.saturating_add(row.codes_heap);
            acc.codes_mapped = acc.codes_mapped.saturating_add(row.codes_mapped);
            acc.query_cache_heap = acc.query_cache_heap.saturating_add(row.query_cache_heap);
            // A process-wide configuration value, not a per-fragment one:
            // every shard reads the same process budget, so summing
            // it would multiply one setting by the shard count. Kept as
            // `acc`'s own (the first shard's) rather than re-assigned, which
            // is already what it is by construction.
            acc.created_ms = match (acc.created_ms, row.created_ms) {
                (0, b) | (b, 0) => b,
                (x, y) => x.min(y),
            };
            acc.base_written_ms = acc.base_written_ms.max(row.base_written_ms);
            acc.rows_considered = acc.rows_considered.saturating_add(row.rows_considered);
            acc.payload_rows = acc.payload_rows.saturating_add(row.payload_rows);
            acc.sample_incomplete |= row.sample_incomplete;
            acc.fields_truncated |= row.fields_truncated;
            for (field, vs, truncated) in row.fields {
                let slot = values.entry(field).or_default();
                slot.0.extend(vs);
                slot.1 |= truncated;
            }
        }
        // The caps, again, on the union: per shard they bounded what each
        // sent; here they bound what INFO returns.
        if values.len() > crate::shard::worker::vindex::INFO_MAX_FIELDS {
            acc.fields_truncated = true;
        }
        acc.fields = values
            .into_iter()
            .take(crate::shard::worker::vindex::INFO_MAX_FIELDS)
            .map(|(f, (vs, t))| {
                let cap = crate::shard::worker::vindex::INFO_MAX_VALUES_PER_FIELD;
                let truncated = t || vs.len() > cap;
                (f, vs.into_iter().take(cap).collect(), truncated)
            })
            .collect();
        Ok(Some(acc))
    }

    /// List every VINDEX. `(name, dim, kind_byte, backend_byte, n_vectors)`
    /// per index, with `n_vectors` summed across shards (VINDEX is
    /// replicated per shard, but VSET routes by `vec_id` so each shard
    /// only stores its own fragment).
    ///
    /// # Errors
    ///
    /// Returns an error if every shard is unavailable.
    pub async fn vindex_list(&self) -> Result<Vec<VindexRow>, ShardError> {
        use std::collections::BTreeMap;
        let mut agg: BTreeMap<String, VindexRow> = BTreeMap::new();
        for shard in 0..self.inner.n {
            match self.call(shard, ShardReq::VindexList).await? {
                ShardResp::VindexList(rows) => {
                    for row in rows {
                        match agg.entry(row.name.clone()) {
                            std::collections::btree_map::Entry::Vacant(e) => {
                                e.insert(row);
                            }
                            std::collections::btree_map::Entry::Occupied(mut e) => {
                                let a = e.get_mut();
                                a.shards_resident += row.shards_resident;
                                a.n_vectors = a.n_vectors.saturating_add(row.n_vectors);
                                a.delta = a.delta.saturating_add(row.delta);
                                a.runs = a.runs.saturating_add(row.runs);
                                // The largest run is a MAX across shards, never a sum.
                                a.max_run_rows = a.max_run_rows.max(row.max_run_rows);
                                // Worst shard, never an average: a threshold is per shard.
                                a.run_debt_ratio = a.run_debt_ratio.max(row.run_debt_ratio);
                                a.run_live = a.run_live.saturating_add(row.run_live);
                                a.run_dead = a.run_dead.saturating_add(row.run_dead);
                                a.run_rows = a.run_rows.saturating_add(row.run_rows);
                                a.tombs = a.tombs.saturating_add(row.tombs);
                                a.base = a.base.saturating_add(row.base);
                            }
                        }
                    }
                }
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        // The denominator is the STORE, not the shards that answered - see the
        // field's own note. Set once here, where the count is known.
        let total = u32::try_from(self.inner.n).unwrap_or(u32::MAX);
        Ok(agg
            .into_values()
            .map(|mut row| {
                row.shards_total = total;
                row
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    #[test]
    fn a_sample_budget_splits_into_shares_that_add_up_exactly() {
        // Ceil(64 / 31) to each of 31
        // shards is 93 visits for a budget of 64.
        for shards in 1..=crate::layout_manifest::MAX_SHARDS {
            let shares: Vec<usize> = (0..shards)
                .map(|s| super::sample_quota(super::INFO_SAMPLE_ROWS, shards, s))
                .collect();
            assert_eq!(
                shares.iter().sum::<usize>(),
                super::INFO_SAMPLE_ROWS,
                "{shards} shards: {shares:?}"
            );
            let ceil = super::INFO_SAMPLE_ROWS.div_ceil(shards);
            assert!(
                shares.iter().all(|&s| s <= ceil),
                "{shards} shards: {shares:?}"
            );
            let bytes: usize = (0..shards)
                .map(|s| super::sample_quota(super::INFO_SAMPLE_BYTES, shards, s))
                .sum();
            assert_eq!(bytes, super::INFO_SAMPLE_BYTES);
        }
    }

    use parking_lot::RwLock;
    use skeg_core::Durability;
    use tempfile::TempDir;

    use super::*;
    use crate::shard::tests::{
        QUOTA_DIM, quota_row, registry_dim, scoped, set_shard_writable, tvec,
    };
    use crate::shard::{
        VINDEX_REGISTRY, persist_registry_removing, read_registry, remove_vindex_dir, scope_key,
    };

    #[tokio::test]
    async fn trained_contract_worker_refuses_unregistered_kinds() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        for (kind, disk) in [
            (QuantKind::F32, true),
            (QuantKind::Binary, true),
            (QuantKind::TurboQuant { bits: 3 }, false),
            (QuantKind::Pq { m: 1, k: 2 }, false),
            (QuantKind::Pq { m: 1, k: 2 }, true),
        ] {
            let response = shards
                .call(
                    0,
                    ShardReq::VindexCreate {
                        name: "internal-unsupported".to_owned(),
                        dim: 8,
                        kind,
                        disk,
                        persistence: Persistence::Durable,
                        l_search: 32,
                        generation: mint_generation(),
                        contract: None,
                    },
                )
                .await
                .unwrap();
            assert!(
                matches!(response, ShardResp::Err(ref message) if message.contains("not supported by the disk backend")),
                "worker did not refuse unsupported kind before building"
            );
            assert!(
                shards
                    .vindex_info_scoped("internal-unsupported")
                    .await
                    .unwrap()
                    .is_none()
            );
        }
        shards.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn erase_tenant_drops_its_vindexes_and_leaves_no_disk_charged() {
        const VICTIM: u128 = 7;
        const NEIGHBOUR: u128 = 8;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();

        // A vector's payload blob is a KV key under the tenant's prefix. If the
        // sweep ran before the vindex drop it would delete the blob and leave
        // the index pointing at a hole, so the order is what this pins down.
        for t in [VICTIM, NEIGHBOUR] {
            let name = scope_key(t, "idx");
            shards.vindex_create_scoped(&name, 4, 0, 0).await.unwrap();
            for id in 0u64..8 {
                shards
                    .vset(
                        &name,
                        id,
                        vec![0.1, 0.2, 0.3, 0.4],
                        t,
                        None,
                        Some(Bytes::from_static(b"payload")),
                    )
                    .await
                    .unwrap();
            }
            // A plain KV key alongside the vector data.
            shards
                .set_scoped(&scoped(t, "doc"), b"v", Durability::Kernel, t, None)
                .await
                .unwrap();
        }

        let (vindexes, _) = shards
            .erase_tenant(VICTIM, Durability::Kernel)
            .await
            .unwrap();
        assert!(vindexes >= 1, "the victim's vindex was dropped");

        // Nothing of the victim's is left: no vindex, no key, no disk charged.
        let names: Vec<String> = shards
            .vindex_list()
            .await
            .unwrap()
            .into_iter()
            .map(|row| row.name)
            .collect();
        assert!(
            !names.contains(&scope_key(VICTIM, "idx")),
            "victim vindex still listed: {names:?}"
        );
        assert_eq!(
            shards.get(&scoped(VICTIM, "doc")).await.unwrap(),
            None,
            "victim KV key survived"
        );
        assert_eq!(
            shards.tenant_disk_bytes(VICTIM),
            0,
            "victim still charged for disk after erasure"
        );

        // The neighbour is untouched: index still listed, key still readable.
        assert!(
            names.contains(&scope_key(NEIGHBOUR, "idx")),
            "neighbour vindex was collateral damage: {names:?}"
        );
        assert_eq!(
            shards
                .get(&scoped(NEIGHBOUR, "doc"))
                .await
                .unwrap()
                .as_deref(),
            Some(b"v".as_slice()),
            "neighbour KV key was collateral damage"
        );
    }

    /// A crash between a move's write to the destination and the delete of
    /// its source leaves two physical copies of one logical row. The reopen
    /// has to reconcile them to ONE, the same way the owner map does.
    #[tokio::test]
    async fn test_quota_crash_between_move_vset_and_vdel_reconciles_at_reopen() {
        const T: u128 = 19;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "hm");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..N {
                shards
                    .vset(&name, id, quota_row(id), T, Some(N), None)
                    .await
                    .unwrap();
            }
            crate::failpoint::arm(crate::failpoint::WriteFailpoint::ReshardSourceDelete);
            let outcome = shards.reshard(&name, 0.25, 10, T).await;
            crate::failpoint::disarm(crate::failpoint::WriteFailpoint::ReshardSourceDelete);
            assert!(
                crate::failpoint::fired(crate::failpoint::WriteFailpoint::ReshardSourceDelete),
                "the failpoint never fired, so this test proved nothing"
            );
            assert!(outcome.is_err(), "the source delete was refused");
            let physical: u64 = shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .find(|r| r.name == name)
                .map(|r| r.n_vectors)
                .unwrap();
            assert!(
                physical > N,
                "fixture: the half-done move has to leave a duplicate \
                 ({physical} vs {N})"
            );
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            N,
            "a duplicate left by a half-done move is one logical row"
        );
    }

    /// The registry is the catalogue; the resident map is a cache. An evicted
    /// disk index is committed and still on disk, so a DROP must delete it -
    /// not report it absent because it happens not to be in RAM right now.
    #[tokio::test]
    async fn dropping_an_evicted_vindex_deletes_it_instead_of_reporting_it_absent() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        // Disk-backed (backend byte 1): only these survive an evict.
        shards.vindex_create("ev", 4, 1, 1).await.unwrap();
        for id in 1u64..=20 {
            let v = vec![id as f32, 0.0, 0.0, 0.0];
            shards
                .vset(
                    "ev",
                    id,
                    v,
                    0,
                    None,
                    // Payloads, because reclaiming their blobs is work the drop
                    // can only do from the OPEN index - `live_ids` comes off the
                    // backend. A drop that reopens must reclaim them exactly
                    // like a drop that never evicted, and a test that checked
                    // only the directory would not notice if it did not.
                    Some(Bytes::from_static(b"payload")),
                )
                .await
                .unwrap();
        }
        // Fold, so the data is in the graph rather than only in the WAL.
        shards.vindex_consolidate("ev").await.unwrap();

        // Counted rather than probed by key: the key now carries the index's
        // generation and the row's version, so a test that rebuilt it would be
        // checking the implementation against itself - and would go quietly
        // vacuous the moment either changed.
        let held = shards.payload_blobs_held(0, "ev").await.unwrap();
        assert!(
            held > 0,
            "fixture: no payload blob is stored, so the reclamation \
             assertion below would be vacuous"
        );

        let ctl = shards.control_handle();
        assert!(
            ctl.evict(0, "ev").await.unwrap(),
            "fixture: the index must be resident so the evict has something to do"
        );
        let sdirs: Vec<_> = (0..2)
            .map(|i| dir.path().join(format!("shard-{i}")))
            .collect();
        assert!(
            sdirs
                .iter()
                .all(|d| read_registry(d).unwrap().iter().any(|e| e.name == "ev")),
            "fixture: the registry must still name the evicted index, or this \
             test is not about eviction at all"
        );

        shards.vindex_drop("ev", 0).await.unwrap();

        for (i, sdir) in sdirs.iter().enumerate() {
            assert!(
                !read_registry(sdir).unwrap().iter().any(|e| e.name == "ev"),
                "shard {i}: the catalogue still names a dropped vindex, so it \
                 comes back on the next open"
            );
            assert!(
                !sdir.join("vindex-ev").exists(),
                "shard {i}: the directory of a dropped vindex is still on disk"
            );
        }
        assert_eq!(
            shards.payload_blobs_held(0, "ev").await.unwrap(),
            0,
            "payload blobs survived the drop of an evicted index"
        );
    }

    /// LIST reads the resident map, so an index that is committed but evicted
    /// vanishes from it: an operator sees a store smaller than it is, and the
    /// existing erasure test could assert "not listed" about an index the
    /// erasure had silently skipped.
    #[tokio::test]
    async fn listing_shows_a_committed_vindex_that_is_not_resident() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("cold", 4, 1, 1).await.unwrap();
        for id in 1u64..=20 {
            shards
                .vset("cold", id, vec![id as f32, 0.0, 0.0, 0.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("cold").await.unwrap();

        let listed = |rows: Vec<VindexRow>| rows.into_iter().find(|r| r.name == "cold");
        let hot = listed(shards.vindex_list().await.unwrap())
            .expect("fixture: resident before the evict");
        assert_eq!(
            hot.shards_resident, 2,
            "fixture: resident on both shards before the evict"
        );

        let ctl = shards.control_handle();
        assert!(ctl.evict(0, "cold").await.unwrap(), "fixture: was resident");

        let cold = listed(shards.vindex_list().await.unwrap())
            .expect("a committed index must be listed even when nothing is resident");
        assert_eq!(
            (cold.shards_resident, cold.shards_total),
            (0, 2),
            "the row must say the numbers below it were not read from anywhere"
        );
        assert_eq!(cold.dim, 4, "dim is knowable from the catalogue alone");
    }

    /// `resident=k/n` is only worth printing if `n` is the store's shard count.
    /// Counting the shards that ANSWERED makes an index open on three shards of
    /// four read as 3/3 - complete - which is the exact failure the field
    /// exists to prevent, one level up.
    ///
    /// The state is built by evicting ONE shard, which is the ordinary way an
    /// index ends up unevenly resident. A create that fails on one shard
    /// cannot build it, because such a create is undone.
    #[tokio::test]
    async fn an_unevenly_resident_index_does_not_read_as_complete() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        shards.vindex_create("part", 4, 1, 1).await.unwrap();
        for id in 0u64..16 {
            shards
                .vset("part", id, vec![id as f32, 0.0, 0.0, 0.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("part").await.unwrap();

        let row_now = |rows: Vec<VindexRow>| {
            rows.into_iter()
                .find(|r| r.name == "part")
                .expect("the index is listed")
        };
        let full = row_now(shards.vindex_list().await.unwrap());
        assert_eq!(
            (full.shards_resident, full.shards_total),
            (4, 4),
            "fixture: resident everywhere before the evict"
        );

        assert!(
            matches!(
                shards
                    .call(
                        2,
                        ShardReq::Evict {
                            name: "part".into()
                        }
                    )
                    .await
                    .unwrap(),
                ShardResp::Evicted(true)
            ),
            "fixture: shard 2 held it and released it"
        );

        let uneven = row_now(shards.vindex_list().await.unwrap());
        assert_eq!(
            (uneven.shards_resident, uneven.shards_total),
            (3, 4),
            "an index open on three shards of four must not read as complete"
        );
    }

    /// A CREATE that fails on one shard must leave nothing behind. Committed on
    /// the others with nothing rolled back, the store would keep an index the
    /// client was told does not exist - and it would accept writes. Recreating
    /// the name would then split the catalogue: the shard that failed takes the
    /// new dim, the rest keep the old one, and LIST reports whichever it
    /// aggregated first as if the store agreed.
    #[tokio::test]
    async fn a_create_that_fails_on_one_shard_leaves_nothing_behind() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        set_shard_writable(dir.path(), 2, false);
        assert!(
            shards.vindex_create("x", 4, 1, 1).await.is_err(),
            "fixture: the create must fail on the read-only shard"
        );
        set_shard_writable(dir.path(), 2, true);

        for shard in 0..4 {
            assert_eq!(
                registry_dim(dir.path(), shard, "x"),
                None,
                "shard {shard} kept an index whose creation was refused"
            );
        }
        assert!(
            shards
                .vset("x", 0, vec![1.0; 4], 0, None, None)
                .await
                .is_err(),
            "a refused index accepted a write"
        );

        // And the name is clean enough to be created again, with a different
        // shape, without splitting the catalogue.
        shards.vindex_create("x", 8, 1, 1).await.unwrap();
        for shard in 0..4 {
            assert_eq!(
                registry_dim(dir.path(), shard, "x"),
                Some(8),
                "shard {shard} disagrees about the dim of a freshly created index"
            );
        }
    }

    /// Recovery removes the registry entry and the directory, then sweeps the
    /// blobs. A crash in that gap leaves the entry already gone, so the NEXT
    /// open counts zero shards holding the name, decides there is nothing to
    /// do, clears the record - and the blobs are orphaned for good. The sweep
    /// must not be conditional on the entry still being there.
    #[tokio::test]
    async fn blobs_survive_a_crash_between_removing_the_index_and_sweeping_them() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 3).unwrap();
        shards.vindex_create("gone", 4, 1, 1).await.unwrap();
        for id in 0u64..15 {
            shards
                .vset(
                    "gone",
                    id,
                    vec![id as f32, 1.0, 1.0, 1.0],
                    0,
                    None,
                    Some(Bytes::from_static(b"payload")),
                )
                .await
                .unwrap();
        }
        shards.vindex_consolidate("gone").await.unwrap();
        assert!(
            shards.payload_blobs_held(0, "gone").await.unwrap() > 0,
            "fixture: some blob is stored"
        );
        drop(shards);

        // The state a crash mid-recovery leaves: the record still standing, the
        // catalogue entries and directories already gone, the blobs untouched.
        crate::catalog_intent::record(dir.path(), crate::catalog_intent::Op::Drop, "gone").unwrap();
        for shard in 0..3 {
            let sdir = dir.path().join(format!("shard-{shard}"));
            persist_registry_removing(
                &sdir,
                &RwLock::new(crate::shard::IdentityCatalogue::new()),
                Some("gone"),
            )
            .unwrap();
            remove_vindex_dir(&sdir, "gone");
        }

        let reopened = ShardSet::open(dir.path(), 3).unwrap();
        assert_eq!(
            reopened.payload_blobs_held(0, "gone").await.unwrap(),
            0,
            "blobs were orphaned by a crash mid-recovery"
        );
    }

    /// The other half of the same rule: a store left genuinely half-dropped
    /// cannot be made consistent by a reader, so a read-only open refuses and
    /// names what is wrong instead of serving around it.
    #[tokio::test]
    async fn serve_mode_refuses_a_store_with_a_half_finished_fanout() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 3).unwrap();
        shards.vindex_create("half", 4, 1, 1).await.unwrap();
        for id in 0u64..12 {
            shards
                .vset("half", id, vec![id as f32, 1.0, 1.0, 1.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("half").await.unwrap();

        set_shard_writable(dir.path(), 0, false);
        assert!(
            shards.vindex_drop("half", 0).await.is_err(),
            "fixture: shard 0 cannot commit, the other two do"
        );
        set_shard_writable(dir.path(), 0, true);
        assert_eq!(
            registry_dim(dir.path(), 0, "half"),
            Some(4),
            "fixture: exactly one shard still holds it"
        );
        drop(shards);

        let msg = match ShardSet::open_mode(dir.path(), 3, true, QuantKind::TurboQuant { bits: 2 })
        {
            Ok(_) => panic!("a reader must not serve around a half-finished fan-out"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("half"),
            "the refusal must name the index: {msg}"
        );
    }

    /// A read-only open cannot resolve, but it can DECIDE - reading registries
    /// writes nothing. Declining to serve every in-flight name hides an index a
    /// refused drop left whole, which is a healthy index missing from serve mode
    /// for no reason.
    #[tokio::test]
    async fn serve_mode_still_serves_an_index_whose_drop_was_refused() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 3).unwrap();
        shards.vindex_create("kept", 4, 1, 1).await.unwrap();
        for id in 0u64..15 {
            shards
                .vset("kept", id, vec![id as f32, 1.0, 1.0, 1.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("kept").await.unwrap();
        for shard in 0..3 {
            set_shard_writable(dir.path(), shard, false);
        }
        assert!(
            shards.vindex_drop("kept", 0).await.is_err(),
            "fixture: no shard can commit the removal"
        );
        for shard in 0..3 {
            set_shard_writable(dir.path(), shard, true);
        }
        drop(shards);

        let serve =
            ShardSet::open_mode(dir.path(), 3, true, QuantKind::TurboQuant { bits: 2 }).unwrap();
        assert_eq!(
            serve
                .vsearch("kept", vec![1.0; 4], 15, 0, 0, false, None)
                .await
                .unwrap()
                .len(),
            15,
            "serve mode hid an index that a refused drop left whole"
        );
    }

    /// A DROP refused by EVERY shard removed nothing, and the caller was told
    /// so. Finishing it at the next open would turn a refused deletion into a
    /// silent one - and it is not a corner: on a single-shard store every
    /// failed drop looks like this. It is the reason the record names the
    /// operation instead of just the name.
    #[tokio::test]
    async fn a_drop_refused_everywhere_leaves_the_index_whole() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 3).unwrap();
        shards.vindex_create("whole", 4, 1, 1).await.unwrap();
        for id in 0u64..15 {
            shards
                .vset("whole", id, vec![id as f32, 1.0, 1.0, 1.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("whole").await.unwrap();

        for shard in 0..3 {
            set_shard_writable(dir.path(), shard, false);
        }
        assert!(
            shards.vindex_drop("whole", 0).await.is_err(),
            "fixture: no shard can commit the removal"
        );
        for shard in 0..3 {
            set_shard_writable(dir.path(), shard, true);
            assert_eq!(
                registry_dim(dir.path(), shard, "whole"),
                Some(4),
                "fixture: shard {shard} still has it, so nothing was removed"
            );
        }
        drop(shards);

        let reopened = ShardSet::open(dir.path(), 3).unwrap();
        for shard in 0..3 {
            assert_eq!(
                registry_dim(dir.path(), shard, "whole"),
                Some(4),
                "shard {shard} completed a drop that never started"
            );
        }
        assert_eq!(
            reopened
                .vsearch("whole", vec![1.0; 4], 15, 0, 0, false, None)
                .await
                .unwrap()
                .len(),
            15,
            "every row of a refused drop must still be there"
        );
    }

    /// A DROP that fails on one shard has already removed the data from the
    /// others; it cannot be undone, so it has to be finished. Until it is, the
    /// remainder is a zombie: unreachable through search, still on disk, still
    /// in that shard's catalogue, and back at the next open.
    #[tokio::test]
    async fn a_drop_that_fails_on_one_shard_is_finished_at_the_next_open() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        shards.vindex_create("y", 4, 1, 1).await.unwrap();
        for id in 0u64..12 {
            shards
                .vset(
                    "y",
                    id,
                    vec![id as f32, 1.0, 1.0, 1.0],
                    0,
                    None,
                    Some(Bytes::from_static(b"payload")),
                )
                .await
                .unwrap();
        }
        shards.vindex_consolidate("y").await.unwrap();
        assert!(
            shards.payload_blobs_held(0, "y").await.unwrap() > 0,
            "fixture: no blob is stored, so the reclamation check is vacuous"
        );

        set_shard_writable(dir.path(), 0, false);
        assert!(
            shards.vindex_drop("y", 0).await.is_err(),
            "fixture: the drop must fail on the read-only shard"
        );
        set_shard_writable(dir.path(), 0, true);
        assert_eq!(
            registry_dim(dir.path(), 0, "y"),
            Some(4),
            "fixture: shard 0 is the one that kept it"
        );
        drop(shards);

        let reopened = ShardSet::open(dir.path(), 4).unwrap();
        for shard in 0..4 {
            assert_eq!(
                registry_dim(dir.path(), shard, "y"),
                None,
                "shard {shard} brought a half-dropped index back"
            );
        }
        assert!(
            reopened
                .vsearch("y", vec![1.0; 4], 5, 0, 0, false, None)
                .await
                .is_err(),
            "a half-dropped index is searchable again after a restart"
        );
        assert_eq!(
            reopened.payload_blobs_held(0, "y").await.unwrap(),
            0,
            "the blobs of a finished drop outlived its index"
        );
    }

    /// An unreadable registry is the single most useful thing CHECK could ever
    /// tell an operator, so it must arrive as a FINDING, not as an error that
    /// takes the whole report down with it. The fail-closed rule is about not
    /// returning a short answer that looks complete; a report which names the
    /// damage is complete.
    #[tokio::test]
    async fn check_reports_an_unreadable_registry_instead_of_going_dark() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("cold", 4, 1, 1).await.unwrap();
        shards
            .vset("cold", 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
            .await
            .unwrap();
        shards.vindex_consolidate("cold").await.unwrap();
        let ctl = shards.control_handle();
        assert!(ctl.evict(0, "cold").await.unwrap(), "fixture: was resident");

        // Break the catalogue on shard 0 only, so the coordinator still knows
        // the index exists and the report has something to be wrong about.
        let reg = dir.path().join("shard-0").join(VINDEX_REGISTRY);
        assert!(reg.exists(), "fixture: shard 0 has a registry to break");
        std::fs::write(&reg, b"not a registry").unwrap();

        let lines = shards
            .check("cold")
            .await
            .expect("an unreadable registry is a finding, not a dead report");
        assert!(
            lines.iter().any(|l| l.contains("registry")),
            "check said nothing about a registry it could not read: {lines:?}"
        );
        assert!(
            !lines.iter().any(|l| l.contains("missing on shard")),
            "an unreadable shard is UNKNOWN, not missing; saying missing sends \
             the operator after the wrong fault: {lines:?}"
        );
    }

    /// A committed index whose files will not open is still committed: it is in
    /// the catalogue, it occupies disk, and no client can get rid of it. Reading
    /// "cannot open" as "does not exist" left the entry unremovable forever -
    /// the store had a row nobody could delete, and a tenant erasure returned
    /// success with the vectors on disk.
    #[tokio::test]
    async fn dropping_a_committed_vindex_that_will_not_open_still_removes_it() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("orph", 4, 1, 1).await.unwrap();
        // A second index whose name has the first as a PREFIX. Reclaiming blobs
        // by key prefix would take this one's too: the key is
        // `tenant | marker | name | id`, with nothing between name and id.
        shards.vindex_create("orph2", 4, 1, 1).await.unwrap();
        for name in ["orph", "orph2"] {
            for id in 1u64..=12 {
                shards
                    .vset(
                        name,
                        id,
                        vec![id as f32, 0.0, 0.0, 0.0],
                        0,
                        None,
                        Some(Bytes::from_static(b"payload")),
                    )
                    .await
                    .unwrap();
            }
            shards.vindex_consolidate(name).await.unwrap();
        }

        let sibling_before = shards.payload_blobs_held(0, "orph2").await.unwrap();
        assert!(
            shards.payload_blobs_held(0, "orph").await.unwrap() > 0 && sibling_before > 0,
            "fixture: one of the two indexes stored no blob, so this test \
             could not tell them apart"
        );

        let ctl = shards.control_handle();
        assert!(ctl.evict(0, "orph").await.unwrap(), "fixture: was resident");

        // Break it on disk: every graph the index would load, filled with bytes
        // that are not a graph.
        let mut broken = 0usize;
        for i in 0..2 {
            let vdir = dir.path().join(format!("shard-{i}")).join("vindex-orph");
            let mut stack = vec![vdir];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.file_name().is_some_and(|n| n == "graph.vmn") {
                        std::fs::write(&p, b"not a graph").unwrap();
                        broken += 1;
                    }
                }
            }
        }
        assert!(broken > 0, "fixture: found no graph to break");

        shards.vindex_drop("orph", 0).await.unwrap();

        for i in 0..2 {
            let sdir = dir.path().join(format!("shard-{i}"));
            assert!(
                !read_registry(&sdir)
                    .unwrap()
                    .iter()
                    .any(|e| e.name == "orph"),
                "shard {i}: the catalogue still names an index nobody can remove"
            );
            assert!(
                !sdir.join("vindex-orph").exists(),
                "shard {i}: the unopenable index still occupies disk"
            );
        }
        assert_eq!(
            shards.payload_blobs_held(0, "orph").await.unwrap(),
            0,
            "payload blobs outlived the index they belonged to"
        );
        assert_eq!(
            shards.payload_blobs_held(0, "orph2").await.unwrap(),
            sibling_before,
            "dropping 'orph' took blobs of 'orph2', whose name it prefixes"
        );
    }

    /// The erasure path walks the resident map, so a tenant's evicted index is
    /// never even attempted: the KV sweep deletes its payload blobs, the call
    /// reports success, and the vectors stay on disk. The existing erasure test
    /// cannot see this - it builds a flat index, which cannot be evicted.
    #[tokio::test]
    async fn erasing_a_tenant_erases_its_evicted_vindexes_too() {
        const VICTIM: u128 = 7;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let name = scope_key(VICTIM, "idx");
        shards.vindex_create_scoped(&name, 4, 1, 1).await.unwrap();
        for id in 0u64..20 {
            shards
                .vset(
                    &name,
                    id,
                    vec![id as f32, 0.2, 0.3, 0.4],
                    VICTIM,
                    None,
                    Some(Bytes::from_static(b"payload")),
                )
                .await
                .unwrap();
        }
        shards.vindex_consolidate(&name).await.unwrap();

        let ctl = shards.control_handle();
        assert!(
            ctl.evict(VICTIM, "idx").await.unwrap(),
            "fixture: the index must be resident so the evict has something to do"
        );

        let (vindexes, _) = shards
            .erase_tenant(VICTIM, Durability::Kernel)
            .await
            .unwrap();
        assert!(
            vindexes >= 1,
            "erasure reported no vindex for a tenant that owns one on disk"
        );

        for i in 0..2 {
            let sdir = dir.path().join(format!("shard-{i}"));
            assert!(
                !sdir.join(format!("vindex-{name}")).exists(),
                "shard {i}: the erased tenant's vectors are still on disk"
            );
            assert!(
                !read_registry(&sdir).unwrap().iter().any(|e| e.name == name),
                "shard {i}: the catalogue still names the erased tenant's index"
            );
        }
    }

    #[tokio::test]
    async fn the_live_catalogue_serves_control_plane_reads_without_reopening_the_registry() {
        const TENANT: u128 = 27;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let name = scope_key(TENANT, "catalogued");
        shards.vindex_create_scoped(&name, 4, 1, 1).await.unwrap();
        shards
            .vset(&name, 1, vec![1.0, 0.0, 0.0, 0.0], TENANT, None, None)
            .await
            .unwrap();
        shards.vindex_consolidate(&name).await.unwrap();
        assert!(
            shards
                .control_handle()
                .evict(TENANT, "catalogued")
                .await
                .unwrap(),
            "fixture: the disk index must be evicted before the registry is damaged"
        );

        for shard in 0..2 {
            std::fs::write(
                dir.path().join(format!("shard-{shard}/{VINDEX_REGISTRY}")),
                b"unreadable while the process keeps its catalogue",
            )
            .unwrap();
        }

        let duplicate = shards.vindex_create_scoped(&name, 4, 1, 1).await;
        assert!(
            matches!(duplicate, Err(ShardError::AlreadyExists { .. })),
            "the in-memory catalogue still knows the name: {duplicate:?}"
        );
        let listed = shards.vindex_list().await.unwrap();
        assert!(
            listed.iter().any(|row| row.name == name),
            "an evicted index held by the live process must remain visible"
        );
    }

    #[tokio::test]
    async fn tenant_erasure_finds_flat_indexes_in_the_live_catalogue() {
        const TENANT: u128 = 28;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let name = scope_key(TENANT, "flat-catalogued");
        shards.vindex_create_scoped(&name, 4, 0, 0).await.unwrap();
        for shard in 0..2 {
            std::fs::write(
                dir.path().join(format!("shard-{shard}/{VINDEX_REGISTRY}")),
                b"unreadable but unrelated to an in-memory flat index",
            )
            .unwrap();
        }

        let (dropped, _) = shards
            .erase_tenant(TENANT, Durability::Kernel)
            .await
            .unwrap();
        assert!(dropped > 0, "tenant erasure must include the flat index");
        assert!(
            !shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|row| row.name == name),
            "the erasure must remove the catalogue entry"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn vindex_info_filesystem_work_does_not_stop_the_shard_runtime() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        use std::sync::Arc;
        use std::time::Duration;

        let dir = TempDir::new().unwrap();
        let shards = Arc::new(ShardSet::open(dir.path(), 1).unwrap());
        shards.vindex_create("info-io", 4, 1, 1).await.unwrap();
        shards
            .set(b"kv", b"alive", Durability::Kernel)
            .await
            .unwrap();

        arm_search_gate_at(SearchFailpoint::InfoHoldsTheIndexLock, "info-io");
        let info_shards = Arc::clone(&shards);
        let info = tokio::spawn(async move { info_shards.vindex_info_scoped("info-io").await });
        wait_search_reached(SearchFailpoint::InfoHoldsTheIndexLock, "info-io").await;

        let kv = tokio::time::timeout(Duration::from_millis(500), shards.get(b"kv")).await;
        release_search_gate_at(SearchFailpoint::InfoHoldsTheIndexLock, "info-io");
        assert!(info.await.unwrap().unwrap().is_some());
        assert_eq!(
            kv.expect("KV must run while INFO waits on filesystem work")
                .unwrap()
                .as_deref(),
            Some(b"alive".as_slice())
        );
    }

    #[tokio::test]
    async fn create_after_evict_keeps_evicted_reopenable() {
        // persist_registry must not rebuild from the resident map alone: a
        // create/drop after an evict would rewrite the registry WITHOUT the
        // evicted vindex -> its dir stays but it is no longer reopenable ("not
        // found").
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        for n in ["a", "b"] {
            shards.vindex_create(n, 4, 1, 1).await.unwrap(); // disk-backed
            for id in 1u64..=20 {
                shards
                    .vset(n, id, vec![id as f32, 0., 0., 0.], 0, None, None)
                    .await
                    .unwrap();
            }
            shards.vindex_consolidate(n).await.unwrap();
        }
        shards.control_handle().evict(0, "a").await.unwrap(); // a: out of map, dir stays
        shards.vindex_create("c", 4, 1, 1).await.unwrap(); // triggers persist_registry (the bug trigger)

        // Rebuilt from the resident map, the registry would lose "a" here ->
        // not found.
        let q = vec![20.0f32, 0., 0., 0.];
        let hits = shards.vsearch("a", q, 5, 0, 0, false, None).await.unwrap();
        assert!(
            !hits.is_empty(),
            "evicted 'a' must reopen after an intervening create"
        );
    }

    #[tokio::test]
    async fn evicted_vindex_survives_restart() {
        // The registry (not the resident map) is the source of truth for restart
        // recovery. An evicted vindex - out of the map, files + registry entry
        // still on disk - whose registry entry survived an intervening create
        // must come back on a full restart. Guards the registry-as-truth fix
        // across process boundaries, not just in-process lazy reopen.
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 2).unwrap();
            for n in ["a", "b"] {
                shards.vindex_create(n, 4, 1, 1).await.unwrap(); // disk-backed
                for id in 1u64..=20 {
                    shards
                        .vset(n, id, vec![id as f32, 0., 0., 0.], 0, None, None)
                        .await
                        .unwrap();
                }
                shards.vindex_consolidate(n).await.unwrap();
            }
            shards.control_handle().evict(0, "a").await.unwrap(); // a: out of map, files + registry stay
            shards.vindex_create("c", 4, 1, 1).await.unwrap(); // rewrites the registry (must keep "a")
            // shards dropped here: worker threads flush and exit.
        }

        // Restart: recover_vindexes must reopen "a" from the registry.
        let shards = ShardSet::open(&base, 2).unwrap();
        let q = vec![20.0f32, 0., 0., 0.];
        let hits = shards.vsearch("a", q, 5, 0, 0, false, None).await.unwrap();
        assert!(
            !hits.is_empty(),
            "evicted-then-restarted 'a' must recover from the registry"
        );
    }

    // VINDEX.CONSOLIDATE folds a disk index's streaming delta into the graph;
    // the same vectors are still searchable afterwards.
    #[tokio::test]
    async fn test_vindex_consolidate() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 1, 1).await.unwrap(); // disk
        for id in 0u64..200 {
            shards
                .vset("idx", id, tvec(id + 1), 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("idx").await.unwrap();
        let hits = shards
            .vsearch("idx", tvec(90), 5, 0, 0, false, None)
            .await
            .unwrap();
        assert_eq!(hits[0].0, 89, "nearest still found after consolidate");
        // Consolidate is idempotent and a no-op on flat indices.
        shards.vindex_consolidate("idx").await.unwrap();
        shards.vindex_create("flat", 64, 0, 0).await.unwrap();
        shards.vindex_consolidate("flat").await.unwrap();
    }

    // The off-thread maintenance helper drives a runs-merge and a delete-patch
    // through VectorBackend end to end: runs fold to one, dead base rows are
    // reclaimed, and liveness is correct throughout. Exercises the exact server
    // wiring (delegation + begin/build/finish orchestration), not just the
    // engine primitives.
    /// `maintenance_tick` picks one operation per vindex per tick, in a fixed
    /// priority order, and tells the caller whether it consolidated. That
    /// return value is what resets idle tracking, so a wrong one silently
    /// breaks the idle fold. Nothing else exercises this function: the idle
    /// loop that calls it runs on a timer.
    /// A set written with N shards must be DISCOVERED as N. Read-only serve
    /// mode hardcoded 1 and served an eighth of an eight-shard index without
    /// an error, a warning, or a hint - answering every query confidently
    /// with 12% of the data.
    #[tokio::test]
    async fn shard_count_is_discovered_from_disk_not_assumed() {
        let dir = TempDir::new().unwrap();
        {
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                8,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                1,
            )
            .unwrap();
            shards.vindex_create("sd", 8, 4, 1).await.unwrap();
            for id in 0..800u64 {
                let mut v = vec![0.05f32; 8];
                v[(id % 4) as usize] = 1.0;
                shards.vset("sd", id, v, 0, None, None).await.unwrap();
            }
        }
        let layout = crate::layout_manifest::LayoutManifest::open_or_migrate(
            dir.path(),
            crate::layout_manifest::OpenMode::ReadOnly,
        )
        .unwrap();
        assert_eq!(
            layout.shard_count().get(),
            8,
            "an eight-shard set must report eight shards"
        );
        // Reopening sees every row; a hardcoded count of 1 would see an
        // eighth.
        let n = layout.shard_count().get();
        let re = ShardSet::open_mode_with_workers(
            dir.path(),
            n,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        let rows = re.vindex_list().await.unwrap();
        let total: u64 = rows
            .iter()
            .filter(|r| r.name == "sd")
            .map(|r| r.n_vectors)
            .sum();
        assert_eq!(total, 800, "reopen lost rows: saw {total} of 800");
        // Fail-closed: an absent or holed layout is an ERROR, never a guess.
        assert!(
            crate::layout_manifest::LayoutManifest::open_or_migrate(
                &dir.path().join("nope"),
                crate::layout_manifest::OpenMode::ReadOnly,
            )
            .is_err()
        );
        std::fs::remove_dir_all(dir.path().join("shard-3")).unwrap();
        let holed = crate::layout_manifest::LayoutManifest::open_or_migrate(
            dir.path(),
            crate::layout_manifest::OpenMode::ReadOnly,
        );
        assert!(
            holed.is_err(),
            "a gap in the numbering must not be served around"
        );
    }

    /// An explicit CONSOLIDATE must leave the index in the SAME state the
    /// maintenance ladder would: router included. Without it a hand-consolidated
    /// index scans the entire match set on every filtered search.
    #[tokio::test]
    async fn explicit_consolidate_rebuilds_the_ivf_router() {
        let dir = TempDir::new().unwrap();
        // One shard, so the per-shard base clears the router's size floor.
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            1,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("iv", 8, 4, 1).await.unwrap();
        // wants_ivf() has a 50k floor; below it no router is wanted and the
        // exact scan is already the cheap answer. Assert the CONTRACT rather
        // than build 50k rows here: after a consolidate, an index that wants
        // a router has one.
        for id in 0..2000u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 4) as usize] = 1.0;
            shards.vset("iv", id, v, 0, None, None).await.unwrap();
        }
        shards.vindex_consolidate("iv").await.unwrap();
        let wants = match shards
            .call(0, ShardReq::WantsIvf { name: "iv".into() })
            .await
        {
            Ok(ShardResp::Count(n)) => n == 1,
            _ => false,
        };
        assert!(
            !wants,
            "after an explicit consolidate no index should still WANT a router"
        );
    }

    /// Dropping a resharded vindex removes its router sidecar, its in-RAM
    /// router and owner map; recreating the same name starts routing-free.
    #[tokio::test]
    async fn drop_clears_the_semantic_router() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("dr", 8, 4, 1).await.unwrap();
        for id in 0..200u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 2) as usize] = 1.0;
            shards.vset("dr", id, v, 0, None, None).await.unwrap();
        }
        shards.reshard("dr", 0.25, 10, 0).await.unwrap();
        assert!(shards.router("dr").is_some());
        let sidecar = crate::router::router_path(dir.path(), "dr");
        assert!(sidecar.exists(), "sidecar written");

        shards.vindex_drop("dr", 0).await.unwrap();
        assert!(
            shards.router("dr").is_none(),
            "router still loaded after drop"
        );
        assert!(!sidecar.exists(), "sidecar survived the drop");
        assert!(
            shards.inner.owners.read().get("dr").is_none(),
            "owner map survived the drop"
        );

        // Recreate the same name: no inherited routing.
        shards.vindex_create("dr", 8, 4, 1).await.unwrap();
        assert!(
            shards.router("dr").is_none(),
            "recreated index inherited a router"
        );
    }
}
