// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The finiteness check answers exactly as the plain one does: the same
//! vectors pass, and a refused vector is refused with the same message.
use super::vector::validate_finite_vector;
use super::*;

/// The check as a plain loop: every component finite, then the squared
/// norm summed in order.
fn reference(vector: &[f32]) -> Result<(), ShardError> {
    if let Some((component, value)) = vector.iter().enumerate().find(|(_, x)| !x.is_finite()) {
        return Err(ShardError::InvalidRequest(format!(
            "vector component {component} must be finite, got {value:?}"
        )));
    }
    let norm_squared = vector
        .iter()
        .fold(0.0f32, |sum, value| value.mul_add(*value, sum));
    if !norm_squared.is_finite() {
        return Err(ShardError::InvalidRequest(
            "vector squared L2 norm must be finite in f32".to_owned(),
        ));
    }
    Ok(())
}

#[test]
fn the_check_answers_as_the_plain_loop_does() {
    let mut checked = 0;
    for len in [1usize, 3, 8, 64, 1024, 4097] {
        // Where a vector of equal components starts to overflow the norm.
        let edge = (f32::MAX / len as f32).sqrt();
        let fills = [
            0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 8.0,
            edge * 0.25,
            edge * 0.5,
            edge * 0.70,
            edge * 0.71,
            edge * 0.99,
            edge,
            edge * 1.01,
            -edge * 1.01,
            f32::MAX,
        ];
        for fill in fills {
            let base = vec![fill; len];
            let mut cases = vec![base.clone()];
            // One outlier among small values, at either end and in between.
            for at in [0, len / 2, len - 1] {
                for odd in [
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::MAX,
                    edge * 2.0,
                ] {
                    let mut v = base.clone();
                    v[at] = odd;
                    cases.push(v);
                }
            }
            for v in cases {
                assert_eq!(
                    format!("{:?}", validate_finite_vector(&v)),
                    format!("{:?}", reference(&v)),
                    "len {len}, fill {fill:e}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "only {checked} vectors were compared");
}
