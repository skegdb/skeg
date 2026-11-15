// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! How a stored key encodes its owner: the tenant prefix and the anonymous
//! subject.

use super::*;

const T: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

#[test]
fn the_owner_is_the_first_sixteen_bytes_zero_for_the_anonymous_subject() {
    assert_eq!(stored(ANONYMOUS, b"k"), [&[0u8; 16][..], b"k"].concat());
    assert_eq!(stored(T, b"k"), [&T.to_le_bytes()[..], b"k"].concat());
    assert_eq!(owner_prefix(T), T.to_le_bytes());
}

#[test]
fn a_stored_key_splits_back_into_its_owner_and_key() {
    for (owner, key) in [
        (ANONYMOUS, &b""[..]),
        (ANONYMOUS, b"k"),
        (T, b""),
        (T, b"a longer key"),
    ] {
        assert_eq!(split(&stored(owner, key)), Some((owner, key)));
    }
    assert_eq!(split(&[7u8; 15]), None, "shorter than an owner");
}

#[test]
fn an_anonymous_key_spelling_a_tenant_is_not_that_tenants_key() {
    let spelled = [&T.to_le_bytes()[..], b"k"].concat();
    assert_ne!(stored(ANONYMOUS, &spelled), stored(T, b"k"));
    assert_eq!(
        split(&stored(ANONYMOUS, &spelled)),
        Some((ANONYMOUS, &spelled[..]))
    );
}

#[test]
fn an_anonymous_key_of_sixteen_zeros_keeps_them() {
    let zeros = [&[0u8; 16][..], b"k"].concat();
    let s = stored(ANONYMOUS, &zeros);
    assert_eq!(s, [&[0u8; 32][..], b"k"].concat());
    assert_eq!(split(&s), Some((ANONYMOUS, &zeros[..])));
}
