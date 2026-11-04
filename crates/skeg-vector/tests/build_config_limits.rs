// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Build knobs feed fixed-width nodes and candidate-list allocations. Invalid
//! values must be configuration errors before graph construction starts.

use std::io::ErrorKind;

use skeg_vector::{VamanaConfig, VamanaIndex};

fn one_row(config: VamanaConfig) -> std::io::Result<VamanaIndex> {
    VamanaIndex::try_build(vec![1.0, 0.0, 0.0, 0.0], vec![7], 4, &config)
}

#[test]
fn fixed_width_build_ceilings_themselves_remain_usable() {
    let config = VamanaConfig {
        r: 64,
        l_build: 8_192,
        medoid_sample: 1,
        ..VamanaConfig::default()
    };
    let index = one_row(config).unwrap();
    assert_eq!(index.len(), 1);
}

#[test]
fn graph_degree_cannot_exceed_the_nodes_physical_width() {
    for r in [0, 65] {
        let config = VamanaConfig {
            r,
            ..VamanaConfig::default()
        };
        let err = one_row(config)
            .err()
            .expect("R outside the node width must not be silently accepted");
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
        assert!(err.to_string().contains("64"), "{err}");
    }
}

#[test]
fn build_list_size_is_bounded_before_candidate_allocation() {
    for l_build in [0, 8_193] {
        let config = VamanaConfig {
            l_build,
            ..VamanaConfig::default()
        };
        let err = one_row(config)
            .err()
            .expect("an invalid build list controls SmallVec allocation");
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
        assert!(err.to_string().contains("8192"), "{err}");
    }
}

#[test]
fn zero_medoid_sample_is_an_error_instead_of_an_index_panic() {
    let config = VamanaConfig {
        medoid_sample: 0,
        ..VamanaConfig::default()
    };
    let err = one_row(config)
        .err()
        .expect("a zero sample indexes an empty sample at build time");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains("medoid_sample"), "{err}");
}

#[test]
fn non_finite_pruning_parameters_are_refused() {
    for (field, config) in [
        (
            "alpha1",
            VamanaConfig {
                alpha1: f32::NAN,
                ..VamanaConfig::default()
            },
        ),
        (
            "alpha2",
            VamanaConfig {
                alpha2: f32::INFINITY,
                ..VamanaConfig::default()
            },
        ),
        (
            "alpha1",
            VamanaConfig {
                alpha1: -1.0,
                ..VamanaConfig::default()
            },
        ),
    ] {
        let err = one_row(config)
            .err()
            .expect("NaN or infinity would make pruning unordered");
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
        assert!(err.to_string().contains(field), "{err}");
    }
}
