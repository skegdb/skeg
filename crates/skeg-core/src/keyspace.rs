// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The stored key space: whose a stored key is.
//!
//! Every user key is stored as `owner(16) ‖ key`: the owner is the tenant's
//! 16-byte id (little-endian `u128`), or sixteen zero bytes for the
//! anonymous subject. Payload blob keys begin with the same sixteen bytes.
//! The owner is in the key, so no path asks which tenants are bound to know
//! whose a key is, and no tenant id is zero.
//!
//! Pure and dependency-free: the verification lab proves it as captured.

/// The bytes of a stored key that name its owner.
pub const OWNER_LEN: usize = 16;

/// The anonymous subject's owner: sixteen zero bytes.
pub const ANONYMOUS: u128 = 0;

/// The sixteen bytes every stored key of `owner` begins with.
#[must_use]
pub fn owner_prefix(owner: u128) -> [u8; OWNER_LEN] {
    owner.to_le_bytes()
}

/// The stored form of `key` written by `owner`.
#[must_use]
pub fn stored(owner: u128, key: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(OWNER_LEN + key.len());
    out.extend_from_slice(&owner_prefix(owner));
    out.extend_from_slice(key);
    out
}

/// A stored key's owner and the key its owner wrote; `None` for bytes too
/// short to hold an owner.
#[must_use]
pub fn split(stored: &[u8]) -> Option<(u128, &[u8])> {
    let (owner, key) = stored.split_at_checked(OWNER_LEN)?;
    let mut bytes = [0u8; OWNER_LEN];
    bytes.copy_from_slice(owner);
    Some((u128::from_le_bytes(bytes), key))
}

#[cfg(test)]
#[path = "keyspace_tests.rs"]
mod tests;
