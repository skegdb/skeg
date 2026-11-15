// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Which payload-blob namespaces the engine can prove are its own.
//!
//! A key's shape does not say who wrote it: before user KV writes to the
//! payload namespace were refused, a user could write any key of a blob's
//! shape, generation included. So a blob is collected only inside a
//! namespace - index name and generation - this shard CERTIFIED: one
//! minted by a create of this build (which already refuses those user
//! writes), found holding no key at all when it was certified, and recorded
//! in `blob-provenance` durably before the index took its first write. Every
//! key of that namespace was then written by the engine, whichever tenant's
//! request it served: the name (scoped by its tenant when it has one) and a
//! freshly minted generation identify the incarnation, and the tenant bytes
//! of a key are the writer's, not something the name could vouch for.
//!
//! - History is never certified: generations from before are absent.
//! - A namespace that already holds a key (an import, a collision) is not
//!   certified, and the converter's import cannot add a key to one that is.
//! - A certification that did not reach the disk does not count: the
//!   registry in memory follows the file, not the intention.
//! - An unreadable registry certifies nothing.
//! - An entry outlives its index - a dropped or ephemeral index's blobs are
//!   collected through it - and goes once neither an index nor a key of
//!   its namespace is left ([`Provenance::compact`]).

use std::collections::BTreeSet;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use skeg_core::VLog;

use super::IndexGeneration;
use super::blobs::parse_payload_blob_key;

const FILE: &str = "blob-provenance";
const TMP: &str = "blob-provenance.tmp";
const MAGIC: &str = "SKBP1";

/// One certified namespace.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Entry {
    pub name: String,
    pub generation: u128,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    (s.len() % 2 == 0)
        .then(|| {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
                .collect()
        })
        .flatten()
}

fn encode(entries: &BTreeSet<Entry>) -> Vec<u8> {
    let mut body = format!("{MAGIC}\n");
    for e in entries {
        body.push_str(&format!(
            "{:032x} {}\n",
            e.generation,
            hex(e.name.as_bytes())
        ));
    }
    format!("{body}crc {:08x}\n", crc32c::crc32c(body.as_bytes())).into_bytes()
}

fn decode(bytes: &[u8]) -> Option<BTreeSet<Entry>> {
    let text = std::str::from_utf8(bytes).ok()?;
    let at = text.rfind("crc ")?;
    let (body, crc) = text.split_at(at);
    if u32::from_str_radix(crc.strip_prefix("crc ")?.strip_suffix('\n')?, 16).ok()?
        != crc32c::crc32c(body.as_bytes())
    {
        return None;
    }
    let mut lines = body.lines();
    if lines.next()? != MAGIC {
        return None;
    }
    let mut out = BTreeSet::new();
    for line in lines {
        let mut f = line.split(' ');
        let generation = u128::from_str_radix(f.next()?, 16).ok()?;
        let name = String::from_utf8(unhex(f.next()?)?).ok()?;
        if f.next().is_some() {
            return None;
        }
        out.insert(Entry { name, generation });
    }
    Some(out)
}

/// The registry of the shard at `dir`, as read back from disk: empty when
/// absent, and when unreadable - an unreadable registry certifies nothing.
pub(crate) fn read(dir: &Path) -> BTreeSet<Entry> {
    match std::fs::read(dir.join(FILE)) {
        Ok(bytes) => decode(&bytes).unwrap_or_else(|| {
            tracing::error!(dir = %dir.display(), "blob-provenance is unreadable: no namespace is certified");
            BTreeSet::new()
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => BTreeSet::new(),
        Err(e) => {
            tracing::error!(dir = %dir.display(), error = %e, "blob-provenance cannot be read: no namespace is certified");
            BTreeSet::new()
        }
    }
}

/// The registry file's length, 0 when absent.
#[cfg(test)]
pub(crate) fn registry_len(dir: &Path) -> u64 {
    std::fs::metadata(dir.join(FILE)).map_or(0, |m| m.len())
}

/// Write `entries` as the registry: a temporary, synced, renamed over the
/// registry, the directory synced. `Ok` only once all of it is done.
fn publish(dir: &Path, entries: &BTreeSet<Entry>, fp_key: &str) -> io::Result<()> {
    let tmp = dir.join(TMP);
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&encode(entries))?;
    skeg_platform::sync_file(&f)?;
    drop(f);
    crate::fp_at!(
        crate::failpoint::WriteFailpoint::ProvenancePublish,
        fp_key,
        Err(io::Error::other("failpoint: provenance not published"))
    );
    std::fs::rename(&tmp, dir.join(FILE))?;
    crate::fp_at!(
        crate::failpoint::WriteFailpoint::ProvenanceDirSync,
        fp_key,
        Err(io::Error::other("failpoint: provenance not made durable"))
    );
    skeg_platform::sync_dir(dir)
}

/// A shard's certified namespaces: those its registry holds durably.
pub(crate) struct Provenance {
    dir: PathBuf,
    durable: BTreeSet<Entry>,
}

impl Provenance {
    pub(crate) fn load(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            durable: read(dir),
        }
    }

    pub(crate) fn certifies(&self, name: &[u8], generation: u128) -> bool {
        // The set is small (bounded by compaction); a scan keeps the key
        // borrowed as bytes.
        self.durable
            .iter()
            .any(|e| e.generation == generation && e.name.as_bytes() == name)
    }

    /// Certify the namespace of a create: only if no key of it exists, and
    /// only once the registry holding it is durable. Says whether it did; a
    /// namespace it did not certify keeps every blob it will hold.
    pub(crate) fn certify(&mut self, vlog: &VLog, name: &str, generation: IndexGeneration) -> bool {
        let mut taken = false;
        vlog.for_each_key(|k| {
            if let Some(b) = parse_payload_blob_key(k) {
                taken |= b.name == name.as_bytes() && b.generation == Some(generation);
            }
        });
        if taken {
            tracing::warn!(
                index = name,
                "a new index's blob namespace already holds keys: not certified, its blobs are never collected"
            );
            return false;
        }
        let mut next = self.durable.clone();
        next.insert(Entry {
            name: name.to_owned(),
            generation: generation.get(),
        });
        match publish(&self.dir, &next, name) {
            Ok(()) => {
                self.durable = next;
                true
            }
            Err(e) => {
                tracing::error!(index = name, error = %e, "certifying a blob namespace failed: its blobs are never collected");
                false
            }
        }
    }

    /// Drop the entries `keep` refuses, durably. On failure the registry
    /// keeps them: an entry too many costs a line, never a key.
    pub(crate) fn compact(&mut self, keep: impl Fn(&Entry) -> bool) {
        let next: BTreeSet<Entry> = self.durable.iter().filter(|e| keep(e)).cloned().collect();
        if next.len() == self.durable.len() {
            return;
        }
        match publish(&self.dir, &next, "") {
            Ok(()) => self.durable = next,
            Err(e) => tracing::error!(error = %e, "compacting blob-provenance failed"),
        }
    }
}

/// The generation the next create of a name mints: a test forcing a
/// collision, by name so that no other test's create takes it.
#[cfg(test)]
pub(crate) static FORCED_GENERATIONS: parking_lot::Mutex<Vec<(String, IndexGeneration)>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn take_forced(name: &str) -> Option<IndexGeneration> {
    let mut forced = FORCED_GENERATIONS.lock();
    let i = forced.iter().position(|(n, _)| n == name)?;
    Some(forced.remove(i).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_reads_back_and_refuses_damage() {
        let e: BTreeSet<Entry> = [Entry {
            name: "a::b c".into(),
            generation: 9,
        }]
        .into();
        let bytes = encode(&e);
        assert_eq!(decode(&bytes), Some(e));
        for i in 0..bytes.len() {
            let mut b = bytes.clone();
            b[i] ^= 1;
            assert_eq!(decode(&b), None, "byte {i}");
        }
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
    }
}
