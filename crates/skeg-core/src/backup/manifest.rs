// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Proposed canonical manifest for a single VLog cut.
//!
//! This module validates a producer's attestations against an independently held
//! inventory. Its hash is an integrity binding, not a signature or a proof of
//! persistence. The caller must obtain the context, inventory and receipt from
//! the trusted producer and derive the durability class from its actual barrier.
//!
//! A VLog cut takes its [`Context`] from here, and `BackupLease::seal` binds
//! the cut's attestations through [`Manifest`] into the export receipt.

use super::{ATTESTATION_VERSION, ObjectAttestation, ObjectId};

/// Domain separator; this encoding is distinct from the older native binding.
pub const DOMAIN: &[u8; 16] = b"SKEG-HOTCOPY-V1\0";
/// Canonical format version, independent of the object attestation version.
pub const FORMAT_VERSION: u16 = 1;
/// SHA-256; no algorithm negotiation is implicit.
pub const ALGORITHM: u8 = 1;
/// Segment prefixes, excluding index.snapshot and the lock file.
pub const RECIPE: u8 = 1;
/// Number of bytes in a canonical header.
pub const HEADER_BYTES: usize = 57;
/// Number of bytes in a canonical object attestation.
pub const OBJECT_BYTES: usize = 78;
/// A segment id is u16; there can be at most this many distinct ids.
pub const MAX_OBJECTS: usize = 65_536;

/// Effective durability of the producer's completed barrier.
///
/// A sealed cut is always synced: there is no Relaxed class, and tag 0 is
/// refused. The caller maps its barrier explicitly, without casting Rust
/// discriminants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// Kernel barrier; do not promote this to Power on unsupported platforms.
    Kernel,
    /// The producer's platform has completed its power-loss barrier.
    Power,
}

/// Trusted identity of a single cut; session identifies the cut within opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Context {
    /// Unique producer incarnation, supplied by the embedding application.
    /// Must not be reused across process restarts. Not an authentication token.
    pub producer: [u8; 16],
    /// Native VLog opening id; unique only within that producer incarnation.
    pub opening: u64,
    /// Native lease session; unique within opening.
    pub session: u64,
    /// Actual completed barrier, not the class the consumer requested.
    pub durability: Durability,
}

/// An entry from the trusted cut inventory, not from the received attestations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectSpec {
    /// Physical identity pinned by the native producer.
    pub object: ObjectId,
    /// Exact immutable prefix length from Begin.
    pub prefix_len: u64,
}

/// Validation errors have fixed size and allocate no diagnostic string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Domain, format, hash algorithm or recipe is not supported.
    Unsupported,
    /// A missing producer incarnation cannot distinguish restarts.
    MissingProducer,
    /// An unknown effective barrier tag was received.
    Durability,
    /// More objects than the native segment id space permits.
    TooManyObjects,
    /// Inventory and attestation counts differ.
    CountMismatch,
    /// An object is from a different opening or cut.
    ForeignObject,
    /// Segment order is not strictly increasing, including duplicate ids.
    Order,
    /// Physical identity or exact prefix differs from the trusted inventory.
    InventoryMismatch,
}

fn class_tag(class: Durability) -> u8 {
    match class {
        Durability::Kernel => 1,
        Durability::Power => 2,
    }
}

/// Encode a validated context and object count. All integers are big endian.
pub fn encode_header(context: Context, count: u32) -> Result<[u8; HEADER_BYTES], Error> {
    if context.producer == [0; 16] {
        return Err(Error::MissingProducer);
    }
    if count > MAX_OBJECTS as u32 {
        return Err(Error::TooManyObjects);
    }
    let mut bytes = [0; HEADER_BYTES];
    bytes[..16].copy_from_slice(DOMAIN);
    bytes[16..18].copy_from_slice(&FORMAT_VERSION.to_be_bytes());
    bytes[18] = ALGORITHM;
    bytes[19] = RECIPE;
    bytes[20] = class_tag(context.durability);
    bytes[21..37].copy_from_slice(&context.producer);
    bytes[37..45].copy_from_slice(&context.opening.to_be_bytes());
    bytes[45..53].copy_from_slice(&context.session.to_be_bytes());
    bytes[53..57].copy_from_slice(&count.to_be_bytes());
    Ok(bytes)
}

/// Decode exactly one fixed-width header, rejecting unknown tags and counts.
/// Framing, truncation and trailing bytes belong to the transport reader.
pub fn decode_header(bytes: &[u8; HEADER_BYTES]) -> Result<(Context, u32), Error> {
    if &bytes[..16] != DOMAIN
        || bytes[16..18] != FORMAT_VERSION.to_be_bytes()
        || bytes[18] != ALGORITHM
        || bytes[19] != RECIPE
    {
        return Err(Error::Unsupported);
    }
    let durability = match bytes[20] {
        1 => Durability::Kernel,
        2 => Durability::Power,
        _ => return Err(Error::Durability),
    };
    let mut producer = [0; 16];
    producer.copy_from_slice(&bytes[21..37]);
    let context = Context {
        producer,
        opening: u64::from_be_bytes(bytes[37..45].try_into().map_err(|_| Error::Unsupported)?),
        session: u64::from_be_bytes(bytes[45..53].try_into().map_err(|_| Error::Unsupported)?),
        durability,
    };
    let count = u32::from_be_bytes(bytes[53..57].try_into().map_err(|_| Error::Unsupported)?);
    encode_header(context, count)?;
    Ok((context, count))
}

/// Encode every native attestation field, including version and physical identity.
/// This function alone does not establish membership in a cut.
pub fn encode_object(a: &ObjectAttestation) -> [u8; OBJECT_BYTES] {
    let mut bytes = [0; OBJECT_BYTES];
    bytes[..4].copy_from_slice(&a.version.to_be_bytes());
    bytes[4..12].copy_from_slice(&a.object.opening.to_be_bytes());
    bytes[12..20].copy_from_slice(&a.object.session.to_be_bytes());
    bytes[20..22].copy_from_slice(&a.object.segment.to_be_bytes());
    bytes[22..30].copy_from_slice(&a.object.dev.to_be_bytes());
    bytes[30..38].copy_from_slice(&a.object.ino.to_be_bytes());
    bytes[38..46].copy_from_slice(&a.prefix_len.to_be_bytes());
    bytes[46..78].copy_from_slice(&a.sha256);
    bytes
}

/// Decode all fields without accepting the attestation into a manifest.
/// Use validate_entry or Manifest::new against the trusted inventory afterwards.
pub fn decode_object(bytes: &[u8; OBJECT_BYTES]) -> ObjectAttestation {
    // Array sizes make every conversion exact; no fallible parsing or allocation.
    let mut opening = [0; 8];
    opening.copy_from_slice(&bytes[4..12]);
    let mut session = [0; 8];
    session.copy_from_slice(&bytes[12..20]);
    let mut segment = [0; 2];
    segment.copy_from_slice(&bytes[20..22]);
    let mut dev = [0; 8];
    dev.copy_from_slice(&bytes[22..30]);
    let mut ino = [0; 8];
    ino.copy_from_slice(&bytes[30..38]);
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&bytes[38..46]);
    let mut version = [0; 4];
    version.copy_from_slice(&bytes[..4]);
    let mut sha256 = [0; 32];
    sha256.copy_from_slice(&bytes[46..78]);
    ObjectAttestation {
        version: u32::from_be_bytes(version),
        object: ObjectId {
            opening: u64::from_be_bytes(opening),
            session: u64::from_be_bytes(session),
            segment: u16::from_be_bytes(segment),
            dev: u64::from_be_bytes(dev),
            ino: u64::from_be_bytes(ino),
        },
        prefix_len: u64::from_be_bytes(prefix),
        sha256,
    }
}

/// Validate one entry; previous is the preceding inventory's segment id.
/// The caller must validate the context and total count separately.
pub fn validate_entry(
    context: Context,
    expected: &ObjectSpec,
    a: &ObjectAttestation,
    previous: Option<u16>,
) -> Result<(), Error> {
    if a.version != ATTESTATION_VERSION {
        return Err(Error::Unsupported);
    }
    if expected.object.opening != context.opening || expected.object.session != context.session {
        return Err(Error::ForeignObject);
    }
    if previous.is_some_and(|id| id >= expected.object.segment) {
        return Err(Error::Order);
    }
    if a.object != expected.object || a.prefix_len != expected.prefix_len {
        return Err(Error::InventoryMismatch);
    }
    Ok(())
}

/// A checked, borrowed inventory. Validation and encoding allocate no heap.
/// Hashing uses SHA-256 incrementally, without collecting the encoded manifest.
pub struct Manifest<'a> {
    header: [u8; HEADER_BYTES],
    attestations: &'a [ObjectAttestation],
}

impl<'a> Manifest<'a> {
    /// Require exactly one supported attestation per inventory entry, in order.
    /// A producer receipt and a consumer's copied bytes are still independent checks.
    pub fn new(
        context: Context,
        inventory: &[ObjectSpec],
        attestations: &'a [ObjectAttestation],
    ) -> Result<Self, Error> {
        if inventory.len() > MAX_OBJECTS {
            return Err(Error::TooManyObjects);
        }
        if inventory.len() != attestations.len() {
            return Err(Error::CountMismatch);
        }
        let header = encode_header(context, inventory.len() as u32)?;
        let mut previous = None;
        for (expected, a) in inventory.iter().zip(attestations) {
            validate_entry(context, expected, a, previous)?;
            previous = Some(expected.object.segment);
        }
        Ok(Self {
            header,
            attestations,
        })
    }

    /// Feed canonical blocks in order into a hash or writer. This does not buffer
    /// the full encoding. A fallible sink must retain its own failure state.
    pub fn visit(&self, mut sink: impl FnMut(&[u8])) {
        sink(&self.header);
        for a in self.attestations {
            sink(&encode_object(a));
        }
    }

    /// Feed a fallible sink, stopping immediately at its first error. A writer
    /// must discard partial output; it must never publish it as a sealed manifest.
    pub fn try_visit<E>(&self, mut sink: impl FnMut(&[u8]) -> Result<(), E>) -> Result<(), E> {
        sink(&self.header)?;
        for a in self.attestations {
            sink(&encode_object(a))?;
        }
        Ok(())
    }

    /// SHA-256 of the complete canonical encoding. Not an authentication MAC.
    #[cfg(not(kani))]
    pub fn binding(&self) -> [u8; 32] {
        use sha2::Digest;
        let mut hash = sha2::Sha256::new();
        self.visit(|block| hash.update(block));
        hash.finalize().into()
    }
}
