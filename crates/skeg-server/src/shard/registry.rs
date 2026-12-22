// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The on-disk vindex registry: the file, its magics and bounds, the record
//! layout, and the read, write and persist routines that publish a shard's
//! catalogue atomically.
//!
//! Items used by the parent, sibling modules and catalogue intent are
//! `pub(super)`; the parent exposes `MAX_VINDEXES_PER_SHARD` at crate scope.

use std::path::Path;

use parking_lot::RwLock;
use skeg_vector::QuantKind;
use skeg_vector::contract::{IndexContract, MAX_CONTRACT_BYTES};

use super::{IdentityCatalogue, IndexGeneration, scope_key, unscope_key, validate_vindex_name};

pub(super) const VINDEX_REGISTRY: &str = "vindexes.registry";
pub(super) const VINDEX_REGISTRY_V2_MAGIC: [u8; 4] = *b"SVI2";
/// V3 adds the 16-byte [`IndexGeneration`] to every record.
const VINDEX_REGISTRY_V3_MAGIC: [u8; 4] = *b"SVI3";
/// V4 adds the index's [`IndexContract`] to every record.
const VINDEX_REGISTRY_V4_MAGIC: [u8; 4] = *b"SVI4";

/// The `u16` that stands where a record's contract would start when none was
/// written. A contract opens with the length of its entries, never zero.
const NO_CONTRACT: [u8; 2] = [0, 0];

/// The most vindexes one shard will hold.
///
/// A bound on the catalogue, not a capacity plan. It exists so the registry
/// has a size the reader can state up front, and so a shard cannot be talked
/// into an unbounded one.
pub(crate) const MAX_VINDEXES_PER_SHARD: usize = 1024;

/// The widest a single registry record can be: a 2-byte name length, a name
/// at the cap `validate_vindex_name` enforces, a 4-byte dim, a 1-byte tier,
/// a 16-byte generation and a contract at its cap.
const MAX_REGISTRY_RECORD: usize = 2 + super::MAX_VINDEX_NAME + 4 + 1 + 16 + MAX_CONTRACT_BYTES;

/// What the registry may weigh: magic, count, and every record at its widest.
///
/// Derived from the two numbers above rather than picked, because the reader
/// and the writer MUST agree. They did not: the reader used the 4 KiB sidecar
/// bound while the writer had none, so sixteen indexes with maximum-length
/// names (8 + 16 x 262 = 4,200 bytes) wrote successfully and then refused to
/// be read back on the next open. A limit only one side knows is not a limit.
const MAX_REGISTRY_BYTES: u64 = (8 + MAX_VINDEXES_PER_SHARD * MAX_REGISTRY_RECORD) as u64;

#[derive(Clone, Debug)]
pub(super) struct RegistryEntry {
    pub(super) name: String,
    pub(super) dim: usize,
    /// Effective VINDEX wire kind. `None` denotes the legacy registry format,
    /// which did not persist a per-index tier.
    pub(super) kind: Option<u8>,
    /// Which incarnation of this name the entry records.
    /// [`IndexGeneration::LEGACY`] for a `SVI2` (or older) file, which
    /// recorded no such thing.
    pub(super) generation: IndexGeneration,
    /// The index's contract. `None` for a record written without one (every
    /// record older than `SVI4`): the open resolves it from the tier byte and
    /// the graph header, as those builds did.
    pub(super) contract: Option<IndexContract>,
}

/// One record as the writer takes it: name, dim, tier byte, generation and
/// contract.
pub(super) type RegistryRecord<'a> = (
    &'a str,
    usize,
    u8,
    IndexGeneration,
    Option<&'a IndexContract>,
);

/// Rewrite the versioned registry: `[SVI4][u32 count]` then
/// `[u16 nlen][name][u32 dim][u8 kind][u128 generation][contract]` per
/// disk-backed VINDEX, the contract being [`IndexContract::encode`] or
/// [`NO_CONTRACT`].
///
/// New fields go at the END of the record: an older reader would still walk
/// the fields before them correctly, so the only thing that stops it opening
/// this file is the magic - a refusal, not a misparse.
#[allow(clippy::cast_possible_truncation)] // index names are short, dims fit u32
pub(super) fn write_registry(
    dir: &Path,
    entries: &[RegistryRecord<'_>],
) -> Result<(), RegistryWriteError> {
    write_registry_io(dir, entries).map_err(|error| RegistryWriteError {
        error,
        published: false,
    })?;
    // From the rename, the new registry is what the directory names: a
    // failure now is a publication not made durable, not a write that did
    // not happen.
    certify_registry(dir).map_err(|error| RegistryWriteError {
        error,
        published: true,
    })
}

/// Make the registry the directory names now durable: a sync of the shard
/// directory. The one way it is certified - after a rewrite, and wherever a
/// registry that already omits a name must be shown durable before the
/// record of that removal goes.
pub(super) fn certify_registry(dir: &Path) -> std::io::Result<()> {
    #[cfg(any(test, feature = "failpoints"))]
    {
        use crate::failpoint::{WriteFailpoint, armed_at, disarm_at};
        let key = dir.display().to_string();
        if armed_at(WriteFailpoint::RegistryDirSyncPersistent, &key) {
            return Err(std::io::Error::other(
                "failpoint: registry directory sync refused",
            ));
        }
        if armed_at(WriteFailpoint::RegistryDirSync, &key) {
            disarm_at(WriteFailpoint::RegistryDirSync, &key);
            return Err(std::io::Error::other(
                "failpoint: registry directory sync refused",
            ));
        }
    }
    skeg_platform::sync_dir(dir)
}

/// A registry write that failed, and whether its rename had already published
/// the new registry. Published means the directory names it now - a reader
/// sees it, and only a crash before the directory reaches the disk can bring
/// the old one back - so the operation it records has happened, uncertified;
/// unpublished means the old registry is still the one in place.
#[derive(Debug)]
pub(super) struct RegistryWriteError {
    pub(super) error: std::io::Error,
    pub(super) published: bool,
}

impl RegistryWriteError {
    /// The kind of the underlying error.
    #[cfg(test)]
    #[must_use]
    pub(super) fn kind(&self) -> std::io::ErrorKind {
        self.error.kind()
    }
}

impl std::fmt::Display for RegistryWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.published {
            write!(
                f,
                "{} (the registry was published; its directory sync failed)",
                self.error
            )
        } else {
            write!(f, "{}", self.error)
        }
    }
}

impl From<RegistryWriteError> for std::io::Error {
    fn from(e: RegistryWriteError) -> Self {
        Self::new(e.error.kind(), e.to_string())
    }
}

/// Everything up to and including the rename that publishes the registry.
#[allow(clippy::cast_possible_truncation)] // index names are short, dims fit u32
fn write_registry_io(dir: &Path, entries: &[RegistryRecord<'_>]) -> std::io::Result<()> {
    let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
    // Refuse BEFORE publishing. The reader enforces the same bound, and a file
    // the writer is willing to produce but the reader will not accept is the
    // worst of both worlds: the write succeeds and the next open fails.
    if entries.len() > MAX_VINDEXES_PER_SHARD {
        return Err(bad(format!(
            "{} vindexes exceeds the {MAX_VINDEXES_PER_SHARD} a shard holds",
            entries.len()
        )));
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(&VINDEX_REGISTRY_V4_MAGIC);
    let count =
        u32::try_from(entries.len()).map_err(|_| bad("entry count overflows u32".to_owned()))?;
    buf.extend_from_slice(&count.to_le_bytes());
    for (name, dim, kind, generation, contract) in entries {
        // Checked, not `as`: a silent truncation writes a length that does not
        // match the bytes beside it, and the reader then walks off into the
        // next record.
        let nlen = u16::try_from(name.len())
            .map_err(|_| bad(format!("vindex name is {} bytes, too long", name.len())))?;
        let dim32 =
            u32::try_from(*dim).map_err(|_| bad(format!("dim {dim} overflows its field")))?;
        buf.extend_from_slice(&nlen.to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&dim32.to_le_bytes());
        buf.push(*kind);
        buf.extend_from_slice(&generation.get().to_le_bytes());
        match contract {
            Some(contract) => {
                // The tier byte is read by builds that know no contract; the
                // two must name one code.
                if contract.code.to_wire() != Some(*kind) {
                    return Err(bad(format!(
                        "vindex '{name}': tier byte {kind} and contract code {:?} disagree",
                        contract.code
                    )));
                }
                let bytes = contract
                    .encode()
                    .map_err(|e| bad(format!("vindex '{name}': {e}")))?;
                buf.extend_from_slice(&bytes);
            }
            None => buf.extend_from_slice(&NO_CONTRACT),
        }
    }
    if buf.len() as u64 > MAX_REGISTRY_BYTES {
        return Err(bad(format!(
            "registry would be {} bytes, over the {MAX_REGISTRY_BYTES} the \
             reader accepts",
            buf.len()
        )));
    }
    // Durable publish, the same discipline as the layout manifest and the
    // generation pointer: write, fsync the file, rename, fsync the directory.
    // A rename whose directory entry has not reached the disk can vanish on
    // reboot, taking the registry - and therefore every index it lists - with
    // it, while the vindex directories sit there unreferenced.
    let tmp = dir.join(format!("{VINDEX_REGISTRY}.tmp"));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, dir.join(VINDEX_REGISTRY))
}

/// Read the registry of on-disk vindexes.
///
/// An ABSENT registry is an empty store - the ordinary state of a fresh data
/// directory. Everything else that does not parse exactly is an error.
///
/// Returning "whatever parsed cleanly" would make indexes silently DISAPPEAR:
/// three of seven entries would read back as three indexes, with full
/// confidence and no warning. That is partial data accepted as complete, so
/// it refuses rather than guesses.
///
/// `kind: None` still means the old `[u32 count]` format, which recorded no
/// tier and legitimately takes the caller's default. A V2 entry naming a wire
/// kind this build does not know is NOT that: it opens the index with the
/// process default quantiser, computing every distance against codes it
/// cannot interpret. Absent and unreadable are different states and only one
/// of them has a safe default.
pub(super) fn read_registry(dir: &Path) -> std::io::Result<Vec<RegistryEntry>> {
    let path = dir.join(VINDEX_REGISTRY);
    let bytes = match skeg_platform::read_bounded(&path, MAX_REGISTRY_BYTES) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);

    // Four shapes, oldest last: V4 (tier + generation + contract), V3 (tier
    // + generation), V2 (tier), and the original headerless count. All four
    // are READ; only V4 is written.
    let (mut pos, versioned, generational, contracted) =
        if bytes.starts_with(&VINDEX_REGISTRY_V4_MAGIC) {
            (4usize, true, true, true)
        } else if bytes.starts_with(&VINDEX_REGISTRY_V3_MAGIC) {
            (4usize, true, true, false)
        } else if bytes.starts_with(&VINDEX_REGISTRY_V2_MAGIC) {
            (4usize, true, false, false)
        } else {
            (0usize, false, false, false)
        };
    if bytes.len() < pos + 4 {
        return Err(bad(format!(
            "{} is {} bytes: too short to hold an entry count",
            path.display(),
            bytes.len()
        )));
    }
    let count = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    // A corrupt count must not drive a huge reservation: every entry is at
    // least a 2-byte length prefix, so it cannot exceed bytes.len()/2. The
    // loop bounds-checks each entry regardless.
    let mut out = Vec::with_capacity(count.min(bytes.len() / 2));
    pos += 4;
    for i in 0..count {
        let short = || {
            bad(format!(
                "{} claims {count} entries but runs out during entry {i}: \
                 refusing to report a truncated registry as a complete one",
                path.display()
            ))
        };
        if pos + 2 > bytes.len() {
            return Err(short());
        }
        let nlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        // The contract's own length is checked when it is decoded; here only
        // its first two bytes, which every record has.
        let tail = 4
            + usize::from(versioned)
            + if generational { 16 } else { 0 }
            + if contracted { 2 } else { 0 };
        if pos + nlen + tail > bytes.len() {
            return Err(short());
        }
        // NOT `from_utf8_lossy`: replacing corrupt bytes with U+FFFD produces a
        // name that no longer matches the directory on disk, so the index
        // quietly cannot be reopened.
        let name = std::str::from_utf8(&bytes[pos..pos + nlen])
            .map_err(|e| {
                bad(format!(
                    "{} entry {i} has a name that is not UTF-8: {e}",
                    path.display()
                ))
            })?
            .to_owned();
        // Valid UTF-8 is not a valid NAME. This string is joined onto the data
        // directory to build a path, and it arrives from a file: `x/../../elsewhere`
        // is perfectly good UTF-8. The protocol already refuses such names on
        // the way in, so the registry refuses them on the way out - one rule,
        // both directions.
        validate_vindex_name(&name).map_err(|e| {
            bad(format!(
                "{} entry {i} has a name this build will not use as a path: {e:?}",
                path.display()
            ))
        })?;
        // And a valid name is not a valid KEY. Everything downstream asks
        // `unscope_key` who owns this index - `EraseTenant` to decide what to
        // destroy, the warm-up to decide whose blobs to read - so a key whose
        // owner cannot be read back unambiguously must not be served under a
        // guess. `scope_key(unscope_key(k))` is the server's own round trip:
        // whatever it does not reproduce, the server did not write. Fail
        // closed and name the key, because the alternative is a silent
        // misattribution to whichever tenant the string happens to spell.
        let (tenant, index) = unscope_key(&name);
        if scope_key(tenant, &index) != name {
            return Err(bad(format!(
                "{} entry {i} is keyed '{name}', which this build cannot \
                 attribute to a tenant: it does not survive the scope round \
                 trip (read back as tenant {tenant}, index '{index}'). \
                 Refusing to open it under a guessed owner.",
                path.display()
            )));
        }
        pos += nlen;
        let dim = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let kind = if versioned {
            let k = bytes[pos];
            pos += 1;
            if QuantKind::from_wire(k).is_none() {
                return Err(bad(format!(
                    "{} entry {i} ({name}) names tier byte {k}, which this \
                     build does not know: refusing to open it with a different \
                     quantiser",
                    path.display()
                )));
            }
            Some(k)
        } else {
            None
        };
        // An index recorded before generations existed HAS no incarnation to
        // name, and inventing one here would move its blobs out from under it.
        // Legacy is not a default standing in for a missing value: it IS the
        // value, and it is what makes the pre-generation blob key readable.
        let generation = if generational {
            let g = IndexGeneration::new(u128::from_le_bytes(
                bytes[pos..pos + 16].try_into().unwrap(),
            ));
            pos += 16;
            g
        } else {
            IndexGeneration::LEGACY
        };
        let contract = if !contracted || bytes[pos..pos + 2] == NO_CONTRACT {
            pos += if contracted { 2 } else { 0 };
            None
        } else {
            let (contract, used) = IndexContract::decode(&bytes[pos..]).map_err(|e| {
                bad(format!(
                    "{} entry {i} ({name}) has a contract this build cannot \
                     read: {e}. Refusing to open it under a guessed one.",
                    path.display()
                ))
            })?;
            pos += used;
            if contract.code.to_wire() != kind {
                return Err(bad(format!(
                    "{} entry {i} ({name}) names tier byte {kind:?} but its \
                     contract names code {:?}",
                    path.display(),
                    contract.code
                )));
            }
            Some(contract)
        };
        out.push(RegistryEntry {
            name,
            dim,
            kind,
            generation,
            contract,
        });
    }
    if pos != bytes.len() {
        return Err(bad(format!(
            "{} has {} bytes after its {count} entries: either the count or \
             the file is wrong",
            path.display(),
            bytes.len() - pos
        )));
    }
    Ok(out)
}

/// The contract an index reopened from `entry` runs under, given the code it
/// opened at and the `L` its graph header carries.
///
/// A recorded contract is the source: one this build does not serve refuses
/// the open, and its `L` wins over the header's, which is the one the last
/// graph build ran with. Its code needs no check here: the reader holds it to
/// the tier byte the open takes its code from. A record without one gets the
/// contract the builds that wrote it used: cosine, that code, that `L`.
///
/// # Errors
/// What this build does not serve.
pub(super) fn open_contract(
    entry: &RegistryEntry,
    code: QuantKind,
    header_l: u32,
) -> Result<IndexContract, String> {
    let Some(contract) = entry.contract else {
        return Ok(IndexContract::legacy_cosine(code, header_l));
    };
    contract.supported().map_err(|e| e.to_string())?;
    Ok(contract)
}

/// Record `contract` for `name` in the registry of the shard at `dir`, which
/// no worker has open. A record that already names it is made durable: what
/// wrote it may have published it and stopped before the sync.
///
/// # Errors
/// The registry does not read, or is not written.
pub(super) fn restore_contract(
    dir: &Path,
    name: &str,
    contract: &IndexContract,
) -> std::io::Result<()> {
    let mut entries = read_registry(dir)?;
    let Some(entry) = entries.iter_mut().find(|e| e.name == name) else {
        return Ok(());
    };
    if entry.contract.as_ref() == Some(contract) {
        return certify_registry(dir);
    }
    entry.contract = Some(*contract);
    entry.kind = contract.code.to_wire();
    let records: Vec<RegistryRecord<'_>> = entries
        .iter()
        .map(|e| {
            (
                e.name.as_str(),
                e.dim,
                e.kind.unwrap_or(1),
                e.generation,
                e.contract.as_ref(),
            )
        })
        .collect();
    write_registry(dir, &records).map_err(Into::into)
}

/// Rewrite the registry (best-effort).
///
/// The registry tracks every on-disk vindex (the `vindex-<name>/` dirs), NOT
/// only the resident ones. An evicted vindex is gone from the map but its dir
/// stays; rebuilding the registry purely from the map would drop it and break
/// lazy reopen + restart recovery. So: start from the existing registry, fold
/// in the resident disk vindexes, then keep only entries whose dir still
/// exists: create adds (dir + map), evict keeps (dir, not in map).
///
/// A DROP is NOT inferred from the filesystem. "Drop prunes (no dir)" only
/// works when the directory is deleted BEFORE the publish, and a DROP commits
/// first: at publish time the directory is still there, so the entry would
/// survive, the commit would republish the index it is meant to remove, and
/// the following delete would leave the registry naming something gone. The
/// next start would then refuse to open, which is precisely the failure
/// commit-first exists to prevent.
///
/// So a removal is stated, not deduced.
pub(super) fn persist_registry(
    dir: &Path,
    catalogue: &RwLock<IdentityCatalogue>,
) -> Result<(), RegistryWriteError> {
    persist_registry_removing(dir, catalogue, None)
}

/// [`persist_registry`], with `removing` naming an entry that must be dropped
/// whether or not its directory is still on disk.
pub(super) fn persist_registry_removing(
    dir: &Path,
    catalogue: &RwLock<IdentityCatalogue>,
    removing: Option<&str>,
) -> Result<(), RegistryWriteError> {
    use std::collections::BTreeMap;
    #[cfg(test)]
    if super::alter_tests::refuses(dir) {
        return Err(RegistryWriteError {
            error: std::io::Error::other("refused by the test"),
            published: false,
        });
    }
    // A registry that will not parse must NOT be rewritten: the file is the
    // only record of what this shard is committed to, and a rewrite that
    // could not read it would be a guess. Leave it for repair and say so;
    // the next successful read picks the work back up.
    let existing = match read_registry(dir) {
        Ok(entries) => entries,
        Err(e) => {
            tracing::error!(
                dir = %dir.display(),
                error = %e,
                "refusing to rewrite an unreadable vindex registry"
            );
            return Err(RegistryWriteError {
                error: e,
                published: false,
            });
        }
    };
    let mut by_name: BTreeMap<String, (usize, u8, IndexGeneration, Option<IndexContract>)> =
        existing
            .into_iter()
            .map(|entry| {
                (
                    entry.name,
                    (
                        entry.dim,
                        entry.kind.unwrap_or(1),
                        entry.generation,
                        entry.contract,
                    ),
                )
            })
            .collect();
    // The catalogue, not the resident map: it names every index this shard
    // holds, open or evicted, and carries the fields the registry persists,
    // so no index has to be opened - and no index's lock has to be taken -
    // to write the catalogue out. Taking them here, under the map's lock and
    // on the shard's runtime, would wait on a search walk holding one and
    // park every request on the shard.
    {
        let held = catalogue.read();
        for (name, identity) in held.iter() {
            if identity.persistence != super::Persistence::Durable {
                // Keyed on PERSISTENCE, not on the backend: an index is
                // recorded because it is meant to come back, not because
                // of the algorithm its searches walk. These were the same
                // test for as long as flat could only mean ephemeral.
                continue;
            }
            by_name.insert(
                name.clone(),
                (
                    identity.dim as usize,
                    identity.kind,
                    identity.incarnation.generation(),
                    identity.contract,
                ),
            );
        }
    }
    // The explicit removal first: the catalogue fold above cannot express it
    // (the index is already out of the catalogue, so it simply is not
    // re-added), and the directory test below cannot either (the directory is
    // still there, deleted only after this commit lands).
    if let Some(gone) = removing {
        by_name.remove(gone);
    }
    by_name.retain(|name, _| dir.join(format!("vindex-{name}")).exists());
    let entries: Vec<RegistryRecord<'_>> = by_name
        .iter()
        .map(|(name, (dim, kind, generation, contract))| {
            (name.as_str(), *dim, *kind, *generation, contract.as_ref())
        })
        .collect();
    write_registry(dir, &entries)
}
