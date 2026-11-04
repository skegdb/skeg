// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Precedence among configuration layers, over every combination of present
//! values.

use skeg_config::layers::*;
fn c(present: bool, value: bool) -> Option<Candidate<bool>> {
    present.then_some(Candidate {
        value,
        location: None,
    })
}
#[test]
fn boolean_presence_and_precedence_exhaustively() {
    for present in 0u8..16 {
        for values in 0u8..16 {
            let candidates = Layers {
                file: c(present & 1 != 0, values & 1 != 0),
                automatic: c(present & 2 != 0, values & 2 != 0),
                environment: c(present & 4 != 0, values & 4 != 0),
                command_line: c(present & 8 != 0, values & 8 != 0),
            };
            let r = resolve(true, candidates, true).unwrap();
            let highest = (0..4).rev().find(|b| present & (1 << b) != 0);
            let expected = highest.map(|b| values & (1 << b) != 0).unwrap_or(true);
            let origin = highest
                .map(|b| {
                    [
                        Layer::File,
                        Layer::Automatic,
                        Layer::Environment,
                        Layer::CommandLine,
                    ][b]
                })
                .unwrap_or(Layer::BuiltIn);
            assert_eq!(r.effective.value, expected);
            assert_eq!(r.effective.origin.layer, origin);
            assert_eq!(r.shadowed.len(), present.count_ones() as usize);
        }
    }
}
