// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Fuzz the index contract decoder.
//!
//! Entry point: `skeg_vector::contract::IndexContract::decode`, read from the
//! registry at every open. The input is given a right length and checksum, so
//! the fuzzer reaches the entries behind them. A contract that decodes must
//! come back the same from its own encoding.

#![no_main]

use libfuzzer_sys::fuzz_target;
use skeg_vector::contract::IndexContract;

fuzz_target!(|data: &[u8]| {
    let _ = IndexContract::decode(data);

    let Ok(len) = u16::try_from(data.len()) else {
        return;
    };
    let mut sealed = len.to_le_bytes().to_vec();
    sealed.extend_from_slice(data);
    sealed.extend_from_slice(&crc32c::crc32c(&sealed).to_le_bytes());
    if let Ok((contract, taken)) = IndexContract::decode(&sealed) {
        assert_eq!(taken, sealed.len());
        let again = contract.encode().expect("a decoded code has a form");
        assert_eq!(IndexContract::decode(&again).unwrap().0, contract);
    }
});
