// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Reading a 0.7 store: logs, base files and replay, against fixtures written by
//! 0.7.0 and 0.7.2.

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::*;
use crate::convert::lock_reopened;

/// The stores written by 0.7.2 and by 0.7.0, with the forms of log and
/// registry each writes.
const STORES: [(&str, WalFormat, RegistryFormat); 2] = [
    ("store-0.7.2-history", WalFormat::V2, RegistryFormat::V2),
    ("store-0.7.0-history", WalFormat::V1, RegistryFormat::Legacy),
];
const V072: &str = "store-0.7.2-history";

fn fixture(store: &str, suffix: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{store}{suffix}"))
}

fn json_of(store: &str, suffix: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture(store, suffix)).unwrap()).unwrap()
}

/// A fixture's store, unpacked; `data` beneath it.
fn unpack(store: &str) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let st = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(fixture(store, ".tgz"))
        .arg("-C")
        .arg(d.path())
        .status()
        .unwrap();
    assert!(st.success());
    d
}

fn read(data: &Path) -> VectorSource {
    let locks = lock_reopened(data).unwrap();
    read_vectors(&locks).unwrap()
}

fn hex_bits(v: &[u32]) -> String {
    v.iter()
        .flat_map(|x| x.to_le_bytes())
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn route(store: &str, id: u64) -> usize {
    let h = json_of(store, ".history.json");
    let key: String = id
        .to_le_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    h["routes"][key].as_u64().unwrap() as usize
}

/// Every record of every log - order, offset, length, kind, id,
/// vector bits - as the expected content has them.
#[test]
fn the_logs_decode_to_the_expected_records() {
    for (store, wal_format, registry_format) in STORES {
        let d = unpack(store);
        let src = read(&d.path().join("data"));
        assert!(src.whole(), "{store}: {:?}", src.defects);
        assert!(
            src.registries
                .iter()
                .all(|(_, r)| r.as_ref().unwrap().format == registry_format),
            "{store}"
        );
        let e = json_of(store, ".expected.json");
        let mut got = BTreeMap::new();
        for ix in &src.indexes {
            assert_eq!(ix.wal.format, wal_format, "{store}");
            assert_eq!(ix.wal.torn_tail, None);
            let records: Vec<Value> = ix
            .wal
            .records
            .iter()
            .enumerate()
            .map(|(seq, r)| {
                let (kind, id, vector) = match &r.op {
                    WalOp::Insert { id, vector } => ("insert", *id, Value::from(hex_bits(vector))),
                    WalOp::Delete { id } => ("delete", *id, Value::Null),
                };
                serde_json::json!({"seq": seq, "offset": r.offset, "len": r.len, "kind": kind, "id": id, "vector": vector})
            })
            .collect();
            got.insert((ix.name.clone(), ix.shard.to_string()), records);
        }
        let mut want = BTreeMap::new();
        for (name, shards) in e["wal"].as_object().unwrap() {
            for (shard, records) in shards.as_object().unwrap() {
                want.insert(
                    (name.clone(), shard.clone()),
                    records.as_array().unwrap().clone(),
                );
            }
        }
        assert_eq!(got.len(), 16, "{store}: two indexes on eight shards");
        assert_eq!(got, want, "{store}");
        assert_eq!(got.values().map(Vec::len).sum::<usize>(), 677, "{store}");
    }
}

/// The base rows, by bits, each on the shard of its id.
#[test]
fn the_base_files_decode_to_the_expected_base() {
    for (store, ..) in STORES {
        let d = unpack(store);
        let src = read(&d.path().join("data"));
        let e = json_of(store, ".expected.json");
        for name in ["docs", "doc"] {
            let mut got = BTreeMap::new();
            for ix in src.indexes.iter().filter(|ix| ix.name == name) {
                for (id, v) in &ix.base.rows {
                    assert_eq!(route(store, *id), ix.shard, "{store} {name} {id}");
                    assert!(got.insert(id.to_string(), hex_bits(v)).is_none());
                }
            }
            let want: BTreeMap<String, String> = e["rows"][name]
                .as_object()
                .unwrap()
                .iter()
                .filter_map(|(id, row)| {
                    row["physical"]["base"]
                        .as_str()
                        .map(|v| (id.clone(), v.to_owned()))
                })
                .collect();
            assert!(!want.is_empty());
            assert_eq!(got, want, "{store} {name}");
        }
    }
}

/// Apart from decoding: the rows the logs leave over the base are
/// the logical content - live rows by bits, deleted and never-written ones
/// absent - and the logs alone leave the delta view.
#[test]
fn the_replay_is_the_expected_content() {
    for (store, ..) in STORES {
        let d = unpack(store);
        let src = read(&d.path().join("data"));
        let e = json_of(store, ".expected.json");
        for name in ["docs", "doc"] {
            let (mut live, mut delta) = (BTreeMap::new(), BTreeMap::new());
            for ix in src.indexes.iter().filter(|ix| ix.name == name) {
                for (id, v) in replay(&ix.base.rows, &ix.wal) {
                    assert!(live.insert(id, hex_bits(&v)).is_none());
                }
                for (id, v) in replay(&[], &ix.wal) {
                    delta.insert(id, hex_bits(&v));
                }
            }
            let rows = e["rows"][name].as_object().unwrap();
            for (id, row) in rows {
                let id: u64 = id.parse().unwrap();
                assert_eq!(
                    live.get(&id).map(String::as_str),
                    row["logical"]["vector"].as_str(),
                    "{name} {id}"
                );
                assert_eq!(
                    delta.get(&id).map(String::as_str),
                    row["physical"]["delta"].as_str(),
                    "{name} {id} delta"
                );
            }
            assert!(
                live.keys().all(|id| rows.contains_key(&id.to_string())),
                "{store} {name}: a row no history wrote"
            );
        }
    }
}

/// Reading takes nothing from the source and changes nothing in it.
#[test]
fn reading_leaves_the_source_as_it_was() {
    for (store, ..) in STORES {
        let d = unpack(store);
        let data = d.path().join("data");
        let before = tree(&data);
        let _ = read(&data);
        assert_eq!(tree(&data), before, "{store}");
    }
}

fn tree(dir: &Path) -> BTreeMap<PathBuf, (u64, u32)> {
    let mut out = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let m = std::fs::symlink_metadata(&p).unwrap();
        if m.is_dir() {
            out.extend(tree(&p));
        } else {
            // Size and a crc of every byte: a segment is mostly holes.
            let mut f = std::fs::File::open(&p).unwrap();
            let (mut crc, mut buf) = (0u32, vec![0u8; 1 << 16]);
            loop {
                let n = f.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                crc = crc32c::crc32c_append(crc, &buf[..n]);
            }
            out.insert(p, (m.len(), crc));
        }
    }
    out
}

/// crc32c written here, bit by bit, so the decoder's checksums are not
/// checked against the crate it uses.
fn crc(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for b in bytes {
        c ^= u32::from(*b);
        for _ in 0..8 {
            c = if c & 1 == 1 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
        }
    }
    !c
}

#[test]
fn the_tests_crc_is_crc32c() {
    assert_eq!(crc(b"123456789"), 0xE306_9283, "the CRC-32C check value");
}

fn insert(id: u64, v: &[f32], framed: bool) -> Vec<u8> {
    let mut r = vec![WAL_INSERT];
    r.extend_from_slice(&id.to_le_bytes());
    for x in v {
        r.extend_from_slice(&x.to_le_bytes());
    }
    if framed {
        r.extend_from_slice(&crc(&r).to_le_bytes());
    }
    r
}

fn delete(id: u64, framed: bool) -> Vec<u8> {
    let mut r = vec![WAL_DELETE];
    r.extend_from_slice(&id.to_le_bytes());
    if framed {
        r.extend_from_slice(&crc(&r).to_le_bytes());
    }
    r
}

fn log(framed: bool, records: &[Vec<u8>]) -> Vec<u8> {
    let mut b = if framed {
        WAL_V2_HEADER.to_vec()
    } else {
        Vec::new()
    };
    for r in records {
        b.extend_from_slice(r);
    }
    b
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn kind_of<T: std::fmt::Debug>(r: Result<T, Defect>) -> (DefectKind, Option<u64>) {
    let d = r.expect_err("refused");
    (d.kind, d.offset)
}

const P: &str = "delta.log";

#[test]
fn a_log_decodes_in_both_forms() {
    for framed in [true, false] {
        let recs = [
            insert(7, &[1.0, -0.0], framed),
            delete(7, framed),
            insert(7, &[2.0, 3.0], framed),
            delete(9, framed),
        ];
        let w = decode_wal(Path::new(P), &log(framed, &recs), 2).unwrap();
        assert_eq!(w.format, if framed { WalFormat::V2 } else { WalFormat::V1 });
        let ops: Vec<_> = w.records.iter().map(|r| r.op.clone()).collect();
        assert_eq!(
            ops,
            [
                WalOp::Insert {
                    id: 7,
                    vector: bits(&[1.0, -0.0])
                },
                WalOp::Delete { id: 7 },
                WalOp::Insert {
                    id: 7,
                    vector: bits(&[2.0, 3.0])
                },
                WalOp::Delete { id: 9 },
            ]
        );
        let start = if framed { 5 } else { 0 };
        let lens: Vec<u64> = recs.iter().map(|r| r.len() as u64).collect();
        let offsets: Vec<u64> = w.records.iter().map(|r| r.offset).collect();
        assert_eq!(
            offsets,
            [
                start,
                start + lens[0],
                start + lens[0] + lens[1],
                start + lens[0] + lens[1] + lens[2]
            ]
        );
        assert_eq!(w.records.iter().map(|r| r.len).collect::<Vec<_>>(), lens);
        assert_eq!(w.torn_tail, None);
    }
    let empty = decode_wal(Path::new(P), b"", 4).unwrap();
    assert_eq!((empty.format, empty.records.len()), (WalFormat::V1, 0));
    let header = decode_wal(Path::new(P), WAL_V2_HEADER, 4).unwrap();
    assert_eq!((header.format, header.records.len()), (WalFormat::V2, 0));
}

#[test]
fn a_damaged_log_is_refused_where_it_is_damaged() {
    let p = Path::new(P);
    let good = || {
        [
            insert(1, &[1.0, 2.0], true),
            insert(2, &[3.0, 4.0], true),
            delete(1, true),
        ]
    };
    // A framed log of a version this reader does not know.
    for head in [&b"SKWL\x04"[..], b"SKWL", b"SKWX\x02", b"\x02rest"] {
        let mut b = head.to_vec();
        b.extend_from_slice(&insert(1, &[1.0, 2.0], false));
        assert_eq!(
            kind_of(decode_wal(p, &b, 2)).0,
            DefectKind::WalBadHeader,
            "{head:?}"
        );
    }
    // A checksum wrong in the middle and on the last record.
    for (which, at) in [(1usize, 5 + 21 + 1), (2, 5 + 21 + 21 + 1)] {
        let mut b = log(true, &good());
        b[at] ^= 1;
        let offset = 5 + 21 * which as u64;
        assert_eq!(
            kind_of(decode_wal(p, &b, 2)),
            (DefectKind::WalChecksum, Some(offset)),
            "record {which}"
        );
    }
    // An op neither insert nor delete, in either form, after a good record.
    for framed in [true, false] {
        let mut b = log(framed, &[insert(1, &[1.0, 2.0], framed)]);
        let at = b.len() as u64;
        b.extend_from_slice(&[7, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            kind_of(decode_wal(p, &b, 2)),
            (DefectKind::WalUnknownOp, Some(at)),
            "framed {framed}"
        );
    }
    // A log written for another dim: records do not line up.
    assert_eq!(
        kind_of(decode_wal(p, &log(true, &good()), 3)),
        (DefectKind::WalChecksum, Some(5))
    );
}

#[test]
fn a_record_cut_short_at_the_end_is_reported_not_decoded() {
    for framed in [true, false] {
        let recs = [
            insert(1, &[1.0, 2.0], framed),
            insert(2, &[3.0, 4.0], framed),
        ];
        let whole = log(framed, &recs);
        for cut in 1..recs[1].len() {
            let b = &whole[..whole.len() - cut];
            let w = decode_wal(Path::new(P), b, 2).unwrap();
            assert_eq!(w.records.len(), 1, "framed {framed} cut {cut}");
            let at = (whole.len() - recs[1].len()) as u64;
            assert_eq!(w.torn_tail, Some((at, (recs[1].len() - cut) as u64)));
            assert_eq!(
                replay(&[], &w),
                BTreeMap::from([(1, bits(&[1.0, 2.0]))]),
                "the prefix 0.7 replays"
            );
        }
    }
}

#[test]
fn replay_applies_the_log_in_order_over_the_base() {
    let base = vec![(1, bits(&[1.0])), (2, bits(&[2.0])), (3, bits(&[3.0]))];
    let w = decode_wal(
        Path::new(P),
        &log(
            true,
            &[
                insert(1, &[10.0], true), // over the base
                delete(2, true),          // a base row
                insert(4, &[4.0], true),
                delete(4, true),
                insert(4, &[40.0], true), // back after a delete
                delete(9, true),          // never there
                insert(5, &[5.0], true),
                insert(5, &[50.0], true), // the last copy wins
            ],
        ),
        1,
    )
    .unwrap();
    assert_eq!(
        replay(&base, &w),
        BTreeMap::from([
            (1, bits(&[10.0])),
            (3, bits(&[3.0])),
            (4, bits(&[40.0])),
            (5, bits(&[50.0]))
        ])
    );
}

fn header(magic: &[u8; 4], n: u32, dim: u32) -> Vec<u8> {
    let mut h = vec![0u8; 64];
    h[0..4].copy_from_slice(magic);
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[8..12].copy_from_slice(&n.to_le_bytes());
    h[12..16].copy_from_slice(&dim.to_le_bytes());
    h
}

fn graph(ids: &[u64], dim: u32) -> Vec<u8> {
    let mut g = header(b"GVMN", ids.len() as u32, dim);
    for id in ids {
        g.extend_from_slice(&id.to_le_bytes());
    }
    g.resize(g.len() + ids.len() * NODE_LEN, 0);
    g
}

fn vectors(rows: &[&[f32]], dim: u32) -> Vec<u8> {
    let mut v = header(b"VBIN", rows.len() as u32, dim);
    for r in rows {
        for x in *r {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    v
}

fn base_of(g: &[u8], v: &[u8]) -> Result<Base, Defect> {
    decode_base(Path::new("graph.vmn"), g, Path::new("vectors.bin"), v)
}

#[test]
fn a_base_decodes_row_by_id() {
    let b = base_of(
        &graph(&[30, 10, 20], 2),
        &vectors(&[&[1.0, 2.0], &[3.0, -0.0], &[5.0, 6.0]], 2),
    )
    .unwrap();
    assert_eq!(b.dim, 2);
    assert_eq!(
        b.rows,
        vec![
            (30, bits(&[1.0, 2.0])),
            (10, bits(&[3.0, -0.0])),
            (20, bits(&[5.0, 6.0]))
        ]
    );
    assert_eq!(
        base_of(&graph(&[], 4), &vectors(&[], 4)).unwrap().rows,
        vec![]
    );
}

#[test]
fn a_damaged_base_is_refused() {
    let (g, v) = (graph(&[1, 2], 2), vectors(&[&[1.0, 2.0], &[3.0, 4.0]], 2));
    let k = |g: &[u8], v: &[u8]| kind_of(base_of(g, v)).0;
    let with = |b: &[u8], at: usize, val: u32| {
        let mut b = b.to_vec();
        b[at..at + 4].copy_from_slice(&val.to_le_bytes());
        b
    };
    assert_eq!(k(&with(&g, 0, 0), &v), DefectKind::BadHeader, "graph magic");
    assert_eq!(
        k(&g, &with(&v, 0, 0)),
        DefectKind::BadHeader,
        "vectors magic"
    );
    assert_eq!(
        k(&with(&g, 4, 2), &v),
        DefectKind::BadHeader,
        "graph version"
    );
    assert_eq!(
        k(&g, &with(&v, 4, 2)),
        DefectKind::BadHeader,
        "vectors version"
    );
    assert_eq!(k(&g[..63], &v), DefectKind::BadHeader, "graph header cut");
    assert_eq!(
        k(&graph(&[1, 2], 0), &vectors(&[&[], &[]], 0)),
        DefectKind::BadHeader,
        "dim 0"
    );
    assert_eq!(
        k(&g, &vectors(&[&[1.0, 2.0, 0.0], &[3.0, 4.0, 0.0]], 3)),
        DefectKind::DimMismatch
    );
    assert_eq!(
        k(&g, &vectors(&[&[1.0, 2.0]], 2)),
        DefectKind::CountMismatch
    );
    assert_eq!(
        k(&g[..g.len() - 1], &v),
        DefectKind::SizeMismatch,
        "graph short"
    );
    assert_eq!(
        k(&[&g[..], &[0]].concat(), &v),
        DefectKind::SizeMismatch,
        "graph long"
    );
    assert_eq!(
        k(&g, &v[..v.len() - 1]),
        DefectKind::SizeMismatch,
        "vectors short"
    );
    assert_eq!(
        k(&g, &[&v[..], &[0]].concat()),
        DefectKind::SizeMismatch,
        "vectors long"
    );
    assert_eq!(
        kind_of(base_of(
            &graph(&[1, 2, 1], 2),
            &vectors(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]], 2)
        )),
        (DefectKind::DuplicateBaseId, Some(64 + 16))
    );
    // Counts out of all proportion to the bytes: refused, nothing allocated
    // for them.
    let huge = with(&with(&g, 8, u32::MAX), 12, u32::MAX);
    let huge_v = with(&with(&v, 8, u32::MAX), 12, u32::MAX);
    assert_eq!(k(&huge, &huge_v), DefectKind::SizeMismatch);
}

fn registry(v2: bool, entries: &[(&[u8], u32)]) -> Vec<u8> {
    let mut b = if v2 { b"SVI2".to_vec() } else { Vec::new() };
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, dim) in entries {
        b.extend_from_slice(&(name.len() as u16).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&dim.to_le_bytes());
        if v2 {
            b.push(1);
        }
    }
    b
}

fn reg(b: &[u8]) -> (Registry, Vec<DefectKind>) {
    let (r, d) = decode_registry(Path::new(REGISTRY), b);
    (r, d.into_iter().map(|d| d.kind).collect())
}

#[test]
fn a_registry_decodes_in_both_forms() {
    for v2 in [true, false] {
        let (r, d) = reg(&registry(v2, &[(b"docs", 4), (b"doc", 8), (b"t::x", 2)]));
        assert!(d.is_empty(), "{d:?}");
        assert_eq!(
            r.format,
            if v2 {
                RegistryFormat::V2
            } else {
                RegistryFormat::Legacy
            }
        );
        let names: Vec<_> = r
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.dim, e.kind))
            .collect();
        let k = v2.then_some(1);
        assert_eq!(names, [("docs", 4, k), ("doc", 8, k), ("t::x", 2, k)]);
    }
}

/// One `SVI4` registry: `docs` with the contract given, `none` without one.
fn svi4(contract: &[u8]) -> Vec<u8> {
    let tq2 = skeg_vector::QuantKind::TurboQuant { bits: 2 }
        .to_wire()
        .unwrap();
    let mut b = b"SVI4".to_vec();
    b.extend_from_slice(&2u32.to_le_bytes());
    for (name, c) in [(&b"docs"[..], contract), (b"none", &[0, 0][..])] {
        b.extend_from_slice(&(name.len() as u16).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.push(tq2);
        b.extend_from_slice(&5u128.to_le_bytes());
        b.extend_from_slice(c);
    }
    b
}

fn tq2_contract() -> Vec<u8> {
    skeg_vector::contract::IndexContract::legacy_cosine(
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        64,
    )
    .encode()
    .unwrap()
}

/// `SVI4`, written by 0.8.2: `SVI3` with each entry's contract after its
/// generation, or a zero length where none was written.
#[test]
fn a_registry_of_0_8_2_decodes_past_each_contract() {
    let (r, d) = reg(&svi4(&tq2_contract()));
    assert!(d.is_empty(), "{d:?}");
    assert_eq!(r.format, RegistryFormat::V4);
    let got: Vec<_> = r
        .entries
        .iter()
        .map(|e| (e.name.as_str(), e.generation))
        .collect();
    assert_eq!(got, [("docs", 5), ("none", 5)]);
}

#[test]
fn a_contract_that_does_not_decode_is_a_defect() {
    let mut c = tq2_contract();
    let last = c.len() - 1;
    c[last] ^= 1;
    let (_, d) = reg(&svi4(&c));
    assert!(d.contains(&DefectKind::RegistryBadContract), "{d:?}");
}

/// `SVI3`, written by 0.8: each entry carries its generation, sixteen bytes
/// little-endian after the tier byte. A cut generation is a cut entry.
#[test]
fn a_registry_of_0_8_decodes_with_each_generation() {
    let mut b = b"SVI3".to_vec();
    b.extend_from_slice(&2u32.to_le_bytes());
    for (name, dim, generation) in [
        (
            &b"fresh"[..],
            4u32,
            0x0123_4567_89ab_cdef_0011_2233_4455_6677u128,
        ),
        (b"legacy", 4, 0),
    ] {
        b.extend_from_slice(&(name.len() as u16).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&dim.to_le_bytes());
        b.push(4);
        b.extend_from_slice(&generation.to_le_bytes());
    }
    let (r, d) = reg(&b);
    assert!(d.is_empty(), "{d:?}");
    assert_eq!(r.format, RegistryFormat::V3);
    let got: Vec<_> = r
        .entries
        .iter()
        .map(|e| (e.name.as_str(), e.dim, e.kind, e.generation))
        .collect();
    assert_eq!(
        got,
        [
            (
                "fresh",
                4,
                Some(4),
                0x0123_4567_89ab_cdef_0011_2233_4455_6677
            ),
            ("legacy", 4, Some(4), 0)
        ]
    );
    let (_, d) = reg(&b[..b.len() - 3]);
    assert_eq!(d, [DefectKind::RegistryTruncated]);
}

#[test]
fn a_damaged_registry_keeps_what_it_decoded_and_says_where() {
    let full = registry(true, &[(b"docs", 4), (b"doc", 8)]);
    // Cut inside the second entry: the first is kept, the cut reported.
    let (r, d) = decode_registry(Path::new(REGISTRY), &full[..full.len() - 2]);
    assert_eq!(r.entries.len(), 1);
    assert_eq!(
        (d[0].kind, d[0].offset),
        (DefectKind::RegistryTruncated, Some(8 + 4 + 2 + 4 + 1))
    );
    assert_eq!(
        reg(&full[..6]).1,
        [DefectKind::RegistryTruncated],
        "inside the count"
    );
    assert_eq!(reg(b"").1, [DefectKind::RegistryTruncated]);
    assert_eq!(
        reg(&[&full[..], b"x"].concat()).1,
        [DefectKind::RegistryTrailingBytes]
    );
    // A count far beyond the bytes: truncated, nothing allocated for it.
    let mut huge = full.clone();
    huge[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let (r, d) = reg(&huge);
    assert_eq!(
        (r.entries.len(), d),
        (2, vec![DefectKind::RegistryTruncated])
    );
    // Names: never converted lossily, never a path.
    let (r, d) = reg(&registry(
        true,
        &[
            (b"ok", 1),
            (b"\xff\xfe", 1),
            (b"a/b", 1),
            (b"", 1),
            (b"x\ny", 1),
            (b"ok", 2),
        ],
    ));
    assert_eq!(
        r.entries
            .iter()
            .map(|e| e.name.as_str())
            .collect::<Vec<_>>(),
        ["ok"]
    );
    assert_eq!(
        d,
        [
            DefectKind::RegistryNameNotUtf8,
            DefectKind::RegistryNameUnsafe,
            DefectKind::RegistryNameUnsafe,
            DefectKind::RegistryNameUnsafe,
            DefectKind::RegistryDuplicateName
        ]
    );
    let long = vec![b'n'; NAME_MAX + 1];
    assert_eq!(
        reg(&registry(true, &[(&long, 1)])).1,
        [DefectKind::RegistryNameUnsafe]
    );
    assert!(reg(&registry(true, &[(&long[..NAME_MAX], 1)])).1.is_empty());
}

struct Failing {
    data: Vec<u8>,
    at: usize,
    pos: usize,
    kind: io::ErrorKind,
}

impl Read for Failing {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.at {
            return Err(io::Error::new(self.kind, "injected"));
        }
        let n = buf
            .len()
            .min(self.at - self.pos)
            .min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

struct Interrupting(io::Cursor<Vec<u8>>, bool);

impl Read for Interrupting {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.1 = !self.1;
        if self.1 {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        let n = buf.len().min(3);
        self.0.read(&mut buf[..n])
    }
}

#[test]
fn a_read_error_is_returned_as_one_not_as_a_short_file() {
    let p = Path::new("x");
    for kind in [
        io::ErrorKind::Other,
        io::ErrorKind::UnexpectedEof,
        io::ErrorKind::PermissionDenied,
    ] {
        let r = Failing {
            data: vec![1; 100],
            at: 40,
            pos: 0,
            kind,
        };
        let e = read_exactly(r, 100, p).expect_err("an error");
        assert_eq!(e.kind(), kind);
        assert!(e.to_string().contains("injected"), "{e}");
    }
    let e = read_exactly(io::Cursor::new(vec![1; 99]), 100, p).expect_err("short");
    assert!(
        e.to_string().contains("changed while it was read: shorter"),
        "{e}"
    );
    let e = read_exactly(io::Cursor::new(vec![1; 101]), 100, p).expect_err("long");
    assert!(
        e.to_string().contains("changed while it was read: longer"),
        "{e}"
    );
    let ok = read_exactly(
        Interrupting(io::Cursor::new((0..100).collect()), false),
        100,
        p,
    )
    .unwrap();
    assert_eq!(ok, (0..100).collect::<Vec<u8>>());
}

fn kinds(src: &VectorSource) -> Vec<(PathBuf, DefectKind)> {
    src.defects
        .iter()
        .map(|d| (d.file.clone(), d.kind))
        .collect()
}

#[test]
fn registry_and_directories_that_disagree_are_reported_both_ways() {
    let d = unpack(V072);
    let data = d.path().join("data");
    std::fs::remove_dir_all(data.join("shard-1/vindex-doc")).unwrap();
    std::fs::create_dir(data.join("shard-2/vindex-ghost")).unwrap();
    std::fs::write(data.join("shard-3/vindex-file"), b"").unwrap();
    std::fs::remove_dir_all(data.join("shard-4/vindex-doc")).unwrap();
    std::os::unix::fs::symlink(
        data.join("shard-5/vindex-doc"),
        data.join("shard-4/vindex-doc"),
    )
    .unwrap();
    let src = read(&data);
    assert_eq!(
        kinds(&src),
        [
            (
                PathBuf::from("shard-1/vindexes.registry"),
                DefectKind::EntryWithoutDirectory
            ),
            (
                PathBuf::from("shard-2/vindex-ghost"),
                DefectKind::DirectoryWithoutEntry
            ),
            (
                PathBuf::from("shard-3/vindex-file"),
                DefectKind::NotADirectory
            ),
            (
                PathBuf::from("shard-4/vindex-doc"),
                DefectKind::NotADirectory
            ),
        ]
    );
    assert!(!src.whole());
    // What was whole is still read: the other indexes are all there.
    assert_eq!(src.indexes.len(), 16 - 2);
}

#[test]
fn an_index_missing_a_file_or_disagreeing_with_its_registry_is_not_read() {
    let d = unpack(V072);
    let data = d.path().join("data");
    std::fs::remove_file(data.join("shard-0/vindex-docs/delta.log")).unwrap();
    std::fs::remove_file(data.join("shard-1/vindex-doc/vectors.bin")).unwrap();
    // shard-2's registry says doc has dim 9.
    let b = registry(true, &[(b"docs", 4), (b"doc", 9)]);
    let old = std::fs::read(data.join("shard-2/vindexes.registry")).unwrap();
    let (old_reg, _) = decode_registry(Path::new(REGISTRY), &old);
    let order: Vec<_> = old_reg.entries.iter().map(|e| e.name.as_str()).collect();
    let b = if order == ["docs", "doc"] {
        b
    } else {
        registry(true, &[(b"doc", 9), (b"docs", 4)])
    };
    std::fs::write(data.join("shard-2/vindexes.registry"), b).unwrap();
    let src = read(&data);
    assert_eq!(
        kinds(&src),
        [
            (
                PathBuf::from("shard-0/vindex-docs/delta.log"),
                DefectKind::MissingFile
            ),
            (
                PathBuf::from("shard-1/vindex-doc/vectors.bin"),
                DefectKind::MissingFile
            ),
            (
                PathBuf::from("shard-2/vindex-doc/graph.vmn"),
                DefectKind::DimMismatch
            ),
        ]
    );
    assert_eq!(src.indexes.len(), 16 - 3);
}

#[test]
fn a_torn_log_is_reported_and_its_prefix_replayed() {
    for (store, ..) in STORES {
        let d = unpack(store);
        let data = d.path().join("data");
        let p = data.join("shard-6/vindex-docs/delta.log");
        let whole = std::fs::read(&p).unwrap();
        let before = read(&data);
        let full = before
            .indexes
            .iter()
            .find(|ix| ix.shard == 6 && ix.name == "docs")
            .unwrap()
            .clone();
        let last = full.wal.records.last().unwrap().clone();
        std::fs::write(&p, &whole[..whole.len() - 3]).unwrap();
        let src = read(&data);
        assert_eq!(
            kinds(&src),
            [(
                PathBuf::from("shard-6/vindex-docs/delta.log"),
                DefectKind::WalTornTail
            )]
        );
        assert_eq!(src.defects[0].offset, Some(last.offset));
        let ix = src
            .indexes
            .iter()
            .find(|ix| ix.shard == 6 && ix.name == "docs")
            .unwrap();
        assert_eq!(
            ix.wal.records,
            full.wal.records[..full.wal.records.len() - 1]
        );
        assert_eq!(ix.wal.torn_tail, Some((last.offset, last.len - 3)));
        // Nothing truncated in the source.
        assert_eq!(std::fs::read(&p).unwrap().len(), whole.len() - 3);
    }
}

#[test]
fn a_damaged_file_refuses_its_index_only() {
    let d = unpack(V072);
    let data = d.path().join("data");
    let p = data.join("shard-7/vindex-doc/delta.log");
    let mut b = std::fs::read(&p).unwrap();
    let at = b.len() - 2;
    b[at] ^= 0xff;
    std::fs::write(&p, b).unwrap();
    let g = data.join("shard-3/vindex-docs/graph.vmn");
    let mut b = std::fs::read(&g).unwrap();
    b.push(0);
    std::fs::write(&g, b).unwrap();
    let src = read(&data);
    assert_eq!(
        kinds(&src),
        [
            (
                PathBuf::from("shard-3/vindex-docs/graph.vmn"),
                DefectKind::SizeMismatch
            ),
            (
                PathBuf::from("shard-7/vindex-doc/delta.log"),
                DefectKind::WalChecksum
            ),
        ]
    );
    assert_eq!(src.indexes.len(), 14);
}

/// A guardrail, not a proof: the reader names none of the engine's or the
/// 0.8 server's decoders.
#[test]
fn the_reader_uses_no_decoder_of_the_engine() {
    let src = include_str!("source072.rs");
    for forbidden in [
        "skeg_vector",
        "skeg_core",
        "crate::shard",
        "super::super",
        "crate::vindex",
        "layout_manifest",
    ] {
        assert!(!src.contains(forbidden), "{forbidden}");
    }
}

#[test]
fn a_router_decodes_in_both_versions_and_refuses_damage() {
    let p = Path::new("router-x.bin");
    let body = |version: u32| {
        let mut b = b"SKRT".to_vec();
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&9u64.to_le_bytes());
        if version == 2 {
            b.extend_from_slice(&0xabcd_u128.to_le_bytes());
        }
        for x in [1.0f32, 0.0, -0.0, 0.5, 0.25, 2.0] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let c = crc(&b);
        b.extend_from_slice(&c.to_le_bytes());
        b
    };
    for version in [1, 2] {
        let r = decode_router(p, &body(version), 2, 3).unwrap();
        assert_eq!((r.k, r.dim, r.epoch), (2, 3, 9));
        assert_eq!(
            r.centroids.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            bits(&[1.0, 0.0, -0.0, 0.5, 0.25, 2.0])
        );
        let good = body(version);
        for at in 0..good.len() {
            let mut b = good.clone();
            b[at] ^= 1;
            assert!(decode_router(p, &b, 2, 3).is_err(), "v{version} byte {at}");
        }
        assert!(decode_router(p, &good[..good.len() - 1], 2, 3).is_err());
        assert!(
            decode_router(p, &good, 3, 3).is_err(),
            "k is the shard count"
        );
        assert!(decode_router(p, &good, 2, 4).is_err(), "dim is the index's");
    }
}

fn v3_insert(id: u64, version: u64, payload_ref: &[u8], vector: &[f32]) -> Vec<u8> {
    let mut b = vec![0u8];
    b.extend_from_slice(&id.to_le_bytes());
    b.extend_from_slice(&version.to_le_bytes());
    b.extend_from_slice(payload_ref);
    for x in vector {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let crc = crc(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

fn v3_delete(id: u64, version: u64) -> Vec<u8> {
    let mut b = vec![1u8];
    b.extend_from_slice(&id.to_le_bytes());
    b.extend_from_slice(&version.to_le_bytes());
    let crc = crc(&b);
    b.extend_from_slice(&crc.to_le_bytes());
    b
}

/// `SKWL\x03`: each record carries its version, an insert its payload
/// reference (unchanged, cleared, or a blob of a version) before the vector.
#[test]
fn a_v3_log_decodes_with_each_records_version() {
    let mut log = b"SKWL\x03".to_vec();
    log.extend(v3_insert(5, 3, &[2, 3, 0, 0, 0, 0, 0, 0, 0], &[1.0, 2.0]));
    log.extend(v3_insert(7, 1, &[1], &[3.0, 4.0]));
    log.extend(v3_delete(6, 4));
    let w = decode_wal(Path::new("delta.log"), &log, 2).unwrap();
    assert_eq!(w.format, WalFormat::V3);
    let got: Vec<_> = w
        .records
        .iter()
        .map(|r| (r.op.clone(), r.version))
        .collect();
    assert_eq!(
        got,
        [
            (
                WalOp::Insert {
                    id: 5,
                    vector: vec![1.0f32.to_bits(), 2.0f32.to_bits()]
                },
                3
            ),
            (
                WalOp::Insert {
                    id: 7,
                    vector: vec![3.0f32.to_bits(), 4.0f32.to_bits()]
                },
                1
            ),
            (WalOp::Delete { id: 6 }, 4),
        ]
    );
    assert_eq!(w.torn_tail, None);
    let refs: Vec<_> = w.records.iter().map(|r| r.payload_ref).collect();
    assert_eq!(
        refs,
        [Some(PayloadRef::Blob(3)), Some(PayloadRef::Cleared), None]
    );
    // A payload reference of no known kind is damage, not a tail.
    let mut bad = b"SKWL\x03".to_vec();
    bad.extend(v3_insert(5, 3, &[7], &[1.0, 2.0]));
    assert_eq!(
        decode_wal(Path::new("d"), &bad, 2).unwrap_err().kind,
        DefectKind::WalUnknownRef
    );
    // Cut inside the reference: a torn tail.
    let mut cut = b"SKWL\x03".to_vec();
    cut.extend(&v3_insert(5, 3, &[2, 3, 0, 0, 0, 0, 0, 0, 0], &[1.0, 2.0])[..20]);
    assert!(
        decode_wal(Path::new("d"), &cut, 2)
            .unwrap()
            .torn_tail
            .is_some()
    );
}

fn layer(rows: &[(u64, f32, u64)]) -> Base {
    Base {
        dim: 1,
        rows: rows
            .iter()
            .map(|(id, x, _)| (*id, vec![x.to_bits()]))
            .collect(),
        versions: rows.iter().map(|(_, _, v)| *v).collect(),
    }
}

fn wal_of(records: &[(WalOp, u64)]) -> Wal {
    Wal {
        format: WalFormat::V3,
        records: records
            .iter()
            .map(|(op, v)| WalRecord {
                offset: 0,
                len: 0,
                op: op.clone(),
                version: *v,
                payload_ref: None,
            })
            .collect(),
        torn_tail: None,
    }
}

/// The engine's rule: a record below what the id already knows is dropped;
/// a delete leaves a tombstone with its version, held or not; a newer run
/// stands over the base. What is live, at which version, and every
/// tombstone.
#[test]
fn a_current_index_replays_by_version_with_its_tombstones() {
    let base = layer(&[(1, 1.0, 1), (2, 2.0, 1), (3, 3.0, 5)]);
    let run = layer(&[(2, 2.5, 2)]);
    let ins = |id, x: f32| WalOp::Insert {
        id,
        vector: vec![x.to_bits()],
    };
    let wal = wal_of(&[
        (ins(1, 1.5), 2),
        (ins(3, 9.0), 4),
        (WalOp::Delete { id: 2 }, 3),
        (WalOp::Delete { id: 9 }, 7),
    ]);
    let r = replay_versioned(Path::new("x"), &base, &[(0, run)], &wal).unwrap();
    assert_eq!(
        r.rows,
        BTreeMap::from([
            (1, (vec![1.5f32.to_bits()], 2)),
            (3, (vec![3.0f32.to_bits()], 5))
        ]),
        "3's record at 4 is below the base's 5 and dropped"
    );
    assert_eq!(
        r.tombstones,
        BTreeMap::from([(2, 3), (9, 7)]),
        "a tombstone of an id no layer holds is kept"
    );
}

/// A newer layer whose copy carries a strictly lower version than an older
/// one: the read rule and the fold rule disagree. Not decided.
#[test]
fn a_newer_layer_with_an_older_version_is_not_decided() {
    let base = layer(&[(1, 1.0, 5)]);
    let run = layer(&[(1, 2.0, 3)]);
    let e = replay_versioned(Path::new("x"), &base, &[(0, run)], &wal_of(&[])).unwrap_err();
    assert_eq!(e.kind, DefectKind::VersionOrder);
}

/// What the log says of a live row's payload is the last insert's word: a
/// blob at a version, or cleared; an `Unchanged` insert says nothing and a
/// delete leaves no row to say it of.
#[test]
fn the_replay_keeps_each_live_rows_last_payload_reference() {
    let ins = |id, x: f32, r| {
        (
            WalOp::Insert {
                id,
                vector: vec![x.to_bits()],
            },
            r,
        )
    };
    let mut wal = wal_of(&[]);
    for (i, ((op, r), v)) in [
        (ins(1, 1.0, Some(PayloadRef::Blob(1))), 1),
        (ins(2, 2.0, Some(PayloadRef::Cleared)), 1),
        (ins(3, 3.0, Some(PayloadRef::Blob(1))), 1),
        (ins(3, 3.5, Some(PayloadRef::Unchanged)), 2),
        (ins(4, 4.0, Some(PayloadRef::Blob(1))), 1),
        ((WalOp::Delete { id: 4 }, None), 2),
    ]
    .into_iter()
    .enumerate()
    {
        wal.records.push(WalRecord {
            offset: i as u64,
            len: 0,
            op,
            version: v,
            payload_ref: r,
        });
    }
    let r = replay_versioned(Path::new("x"), &layer(&[]), &[], &wal).unwrap();
    assert_eq!(
        r.refs,
        BTreeMap::from([(1, PayloadRef::Blob(1)), (2, PayloadRef::Cleared)])
    );
}

fn intents(body: &str) -> Vec<u8> {
    format!("SCI1\n{body}crc={:08x}\n", crc(body.as_bytes())).into_bytes()
}

/// `catalog-intents`: `SCI1`, one `op name` line per operation in flight,
/// then the checksum of those lines. Read whole and checked, as the engine
/// reads it: a file that only looks empty is no file of nothing pending.
#[test]
fn the_catalogue_intents_decode_only_when_whole() {
    let p = Path::new("catalog-intents");
    assert_eq!(
        decode_intents(p, &intents("")).unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(
        decode_intents(p, &intents("create docs\ndrop t::x\n")).unwrap(),
        ["create docs", "drop t::x"]
    );
    for bad in [
        b"SCI1\ncrc=garbage\n".to_vec(),
        b"SCI1\ncrc=00000000\n"
            .to_vec()
            .into_iter()
            .chain(*b"x")
            .collect(),
        {
            let mut b = intents("create docs\n");
            b[6] ^= 1;
            b
        },
        // Well-formed lines under the checksum of other lines: only the
        // checksum tells.
        format!("SCI1\ncreate docs\ncrc={:08x}\n", crc(b"create doct\n")).into_bytes(),
        intents("rename docs\n"),
        intents("create ../x\n"),
        intents("create\n"),
        b"SCI2\ncrc=00000000\n".to_vec(),
    ] {
        let e = decode_intents(p, &bad).unwrap_err();
        assert_eq!(
            e.kind,
            DefectKind::CatalogueIntent,
            "{:?}",
            String::from_utf8_lossy(&bad)
        );
    }
}

/// A router's size is counted where it cannot wrap: 65,536 centroids of
/// 65,536 dims are 2^32 of them, past what a `u32` holds.
#[test]
fn a_router_s_size_is_counted_past_u32() {
    use super::router_size;
    assert_eq!(router_size(2, 3, 24), Some((6, 24 + 6 * 4 + 4)));
    assert_eq!(
        router_size(1 << 16, 1 << 16, 40).map(|(n, _)| n),
        Some(1 << 32)
    );
    assert_eq!(
        router_size(u32::MAX, u32::MAX, 40),
        None,
        "its length in bytes overflows"
    );
}
