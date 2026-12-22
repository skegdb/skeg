// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What this server can do, said once, in one map, so a client reads it
//! instead of keeping a table per version.
//!
//! One construction, two surfaces: the whole reply of `SKEG.CAPABILITIES`,
//! and the value of the `skeg` key in `HELLO` when the connection's
//! resulting protocol is RESP3.
//!
//! Unlike `EXPLAIN`'s text this is a contract, with one evolution rule
//! for all of 0.8.x: the keys below never disappear or change type, feature
//! names and `limits` entries can only be added, and a name never changes
//! meaning; a feature to be retired stays accepted for 0.8.x, and an
//! incompatible contract would be a new, explicitly versioned line. A
//! client ignores what it does not know and reads arrays by membership,
//! not position, except `kinds`, whose order is the wire's. `features` is
//! therefore a property of the build, not of the configuration: what this
//! process does with it is `access_mode` and `auth`.
//!
//! `features` describes the protocol surface: the commands and forms this
//! build parses and can execute. Whether THIS process lets them run is
//! said separately, by `access_mode` (a serve process refuses every
//! mutation while still parsing every command) and `auth` (`supported`:
//! a tenant backend is configured; `required`: it is strict, and nothing
//! but a `HELLO` carrying `AUTH`, on RESP2 or RESP3, runs before
//! authentication).
//!
//! Every value is the constant the server enforces, read from where it is
//! enforced, not a copy: the kinds and their dimension rule from the wire
//! table and `QuantKind::required_dim_multiple`, which `validate_dim` uses, the
//! default kind from the constant `VINDEX.CREATE` applies, the limits from
//! the clamps and ceilings `VSEARCH`, `VINDEX.CREATE`, `VSET` and `VMSET`
//! apply. The limits are ceilings, not admission: memory, the ingress budget
//! and quotas can refuse a request under them. O(1): no
//! shard is asked, nothing beyond the map is allocated, and the command
//! follows the normal authentication and admission rules.

use bytes::Bytes;
use skeg_resp3::Frame;
use skeg_vector::QuantKind;

/// The features a client can check for before using them: the build's
/// surface, the same on every process of this version.
const FEATURES: &[&str] = &[
    "vindex.info",
    "vindex.create.keywords",
    "vindex.create.persistence",
    "vindex.create.l",
    "vindex.create.ifnotexists",
    "vindex.alter",
    "vsearch.withpayload",
    "vsearch.filter",
    "vsearch.explain",
    "vget.withpayload",
];

/// What this process does with the surface: read from the process's
/// configuration, not from the build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ServerProfile<'a> {
    pub version: &'a str,
    /// The kind `VINDEX.CREATE` uses when the request names none.
    pub create_default_kind: u8,
    pub max_dim: usize,
    pub max_k: usize,
    pub max_l: usize,
    /// Items in one `SKEG.VMSET`.
    pub vmset_max_items: usize,
    /// The vector arguments' bytes summed over one `SKEG.VMSET`; payloads
    /// are not counted.
    pub vmset_max_vector_bytes: usize,
    /// One item's payload, `SKEG.VSET` or `SKEG.VMSET`.
    pub payload_max_bytes: usize,
    /// The longest index name this connection may create: the stored limit
    /// less its tenant's scope.
    pub index_name_max_bytes: usize,
    /// Serve mode: every mutation is refused.
    pub read_only: bool,
    /// A tenant backend is configured (`HELLO 2|3 AUTH` means something).
    pub auth_supported: bool,
    /// That backend is strict: nothing but `HELLO` runs before a verified
    /// `AUTH`.
    pub auth_required: bool,
    /// The memory profile in force, and the placement it and the flags ask
    /// of disk indexes: an intent, not any index's backing (`VINDEX.INFO`
    /// says that).
    pub memory_profile: &'a str,
    pub graph_pageable: bool,
    pub codes_pageable: bool,
}

/// A placement's word: `pageable`, never `cold`, since an open may have
/// touched every page.
pub(crate) fn backing_word(pageable: bool) -> &'static str {
    if pageable { "pageable" } else { "heap" }
}

fn bulk(s: &str) -> Frame {
    Frame::Bulk(Bytes::copy_from_slice(s.as_bytes()))
}

fn bulk_static(s: &'static str) -> Frame {
    Frame::Bulk(Bytes::from_static(s.as_bytes()))
}

/// The capabilities map for `profile`.
pub(crate) fn capabilities(profile: ServerProfile<'_>) -> Frame {
    // Every wire kind has a rule: the table only holds supported tiers.
    let wire: Vec<(&'static str, usize)> = QuantKind::wire_kinds()
        .iter()
        .filter_map(|(_, kind)| {
            let name = kind.wire_name()?;
            let multiple = kind.required_dim_multiple()?.get();
            Some((name, multiple))
        })
        .collect();
    let kinds: Vec<Frame> = wire.iter().map(|(name, _)| bulk_static(name)).collect();
    let int = |n: usize| Frame::Integer(i64::try_from(n).expect("a small limit"));
    let constraints: Vec<(Frame, Frame)> = wire
        .iter()
        .map(|(name, multiple)| {
            (
                bulk_static(name),
                Frame::Map(vec![(bulk_static("dim_multiple"), int(*multiple))]),
            )
        })
        .collect();
    let default_kind = QuantKind::from_wire(profile.create_default_kind)
        .and_then(|k| k.wire_name())
        .expect("the create default is a wire kind");
    let features: Vec<Frame> = FEATURES.iter().map(|f| bulk_static(f)).collect();
    Frame::Map(vec![
        (bulk_static("server"), bulk_static("skeg")),
        (bulk_static("version"), bulk(profile.version)),
        (bulk_static("wire"), bulk_static("resp")),
        (
            bulk_static("resp_versions"),
            Frame::Array(vec![Frame::Integer(2), Frame::Integer(3)]),
        ),
        (bulk_static("kinds"), Frame::Array(kinds)),
        (bulk_static("kind_constraints"), Frame::Map(constraints)),
        (
            bulk_static("create_default_kind"),
            bulk_static(default_kind),
        ),
        // Two properties, advertised separately because that is how
        // `SKEG.VINDEX.CREATE` takes them: `backends` is the search
        // algorithm, `persistence` whether the index survives a restart.
        // Not every pairing is accepted - a durable flat index and an
        // ephemeral disk index are not offered - and
        // the create's own refusals name which, rather than this map
        // enumerating pairs a client would then have to parse.
        (
            bulk_static("backends"),
            Frame::Array(vec![bulk_static("flat"), bulk_static("disk")]),
        ),
        (
            bulk_static("persistence"),
            Frame::Array(vec![bulk_static("ephemeral"), bulk_static("durable")]),
        ),
        (bulk_static("features"), Frame::Array(features)),
        (
            bulk_static("limits"),
            Frame::Map(vec![
                (bulk_static("max_dim"), int(profile.max_dim)),
                (bulk_static("max_k"), int(profile.max_k)),
                (bulk_static("max_l"), int(profile.max_l)),
                (bulk_static("vmset_max_items"), int(profile.vmset_max_items)),
                (
                    bulk_static("vmset_max_vector_bytes"),
                    int(profile.vmset_max_vector_bytes),
                ),
                (
                    bulk_static("payload_max_bytes"),
                    int(profile.payload_max_bytes),
                ),
                (
                    bulk_static("index_name_max_bytes"),
                    int(profile.index_name_max_bytes),
                ),
            ]),
        ),
        (
            bulk_static("access_mode"),
            bulk_static(if profile.read_only {
                "read-only"
            } else {
                "read-write"
            }),
        ),
        (bulk_static("memory_profile"), bulk(profile.memory_profile)),
        (
            bulk_static("graph_placement"),
            bulk_static(backing_word(profile.graph_pageable)),
        ),
        (
            bulk_static("codes_placement"),
            bulk_static(backing_word(profile.codes_pageable)),
        ),
        (
            bulk_static("auth"),
            Frame::Map(vec![
                (
                    bulk_static("supported"),
                    Frame::Boolean(profile.auth_supported),
                ),
                (
                    bulk_static("required"),
                    Frame::Boolean(profile.auth_required),
                ),
            ]),
        ),
    ])
}
