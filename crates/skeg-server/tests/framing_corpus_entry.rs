// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The framing corpus of the release laboratory, fed to the
//! server's own decoders - RESP's `FrameDecoder`, the native `FrameParser` -
//! chunk by chunk as each case schedules it. One observation per case is
//! written out, `{id, frames, state}`, in the reference's own terms; the
//! comparison against the independent reference is done outside, by the
//! laboratory, so the entry cannot grade itself.
//!
//! Run by the laboratory, not by the suite:
//! `SKEG_FRAMING_CORPUS=<corpus.json> SKEG_FRAMING_OUT=<observed.json> cargo test
//! --test framing_corpus_entry -- --ignored`.

use bytes::BytesMut;
use serde_json::{Value, json};
use skeg_resp3::{Frame, FrameDecoder};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("corpus hex"))
        .collect()
}

fn resp(f: &Frame) -> Value {
    let list = |v: &[Frame]| Value::Array(v.iter().map(resp).collect());
    match f {
        Frame::Simple(s) => json!(["simple", s]),
        Frame::Error(s) => json!(["error", s]),
        Frame::Integer(n) => json!(["integer", n]),
        Frame::Bulk(b) => json!(["bulk", hex(b)]),
        Frame::Null => json!(["null", null]),
        Frame::Array(v) => json!(["array", list(v)]),
        Frame::BlobError { code, message } => {
            json!(["blob_error", hex(format!("{code} {message}").as_bytes())])
        }
        Frame::Boolean(b) => json!(["boolean", b]),
        Frame::Double(d) => json!(["double", d.to_string()]),
        Frame::Map(kv) => json!([
            "map",
            kv.iter()
                .flat_map(|(k, v)| [resp(k), resp(v)])
                .collect::<Vec<_>>()
        ]),
        Frame::Set(v) => json!(["set", list(v)]),
        Frame::Push(v) => json!(["push", list(v)]),
        Frame::Verbatim { fmt, data } => {
            json!(["verbatim", format!("{}3a{}", hex(fmt), hex(data))])
        }
        Frame::BigNumber(s) => json!(["bignumber", s]),
    }
}

fn observe(case: &Value) -> Value {
    let chunks: Vec<Vec<u8>> = case["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| unhex(c.as_str().unwrap()))
        .collect();
    let mut frames = Vec::new();
    let state = if case["protocol"] == "resp" {
        let mut d = FrameDecoder::new();
        let mut rejected = false;
        'feed: for c in &chunks {
            d.feed(c);
            loop {
                match d.decode() {
                    Ok(Some(f)) => frames.push(resp(&f)),
                    Ok(None) => break,
                    Err(_) => {
                        rejected = true;
                        break 'feed;
                    }
                }
            }
        }
        if rejected {
            "reject"
        } else if d.buffered() > 0 || frames.is_empty() {
            "incomplete"
        } else {
            "complete"
        }
    } else {
        let mut p = skeg_proto::FrameParser::new();
        let (mut fed, mut used, mut rejected) = (0usize, 0usize, false);
        'feed: for c in &chunks {
            fed += c.len();
            let mut input = BytesMut::from(&c[..]);
            loop {
                match p.feed(&mut input) {
                    Ok(Some(f)) => {
                        used += 24 + f.payload.len();
                        frames.push(json!({"version": f.header.version, "op": f.header.op as u8, "request": f.header.req_id, "payload": hex(&f.payload)}));
                    }
                    Ok(None) => break,
                    Err(_) => {
                        rejected = true;
                        break 'feed;
                    }
                }
            }
        }
        if rejected {
            "reject"
        } else if fed > used || frames.is_empty() {
            "incomplete"
        } else {
            "complete"
        }
    };
    json!({"id": case["id"], "frames": frames, "state": state})
}

#[test]
#[ignore = "run by the release laboratory with its corpus"]
fn ph2_corpus_through_the_server_decoders() {
    let corpus = std::env::var("SKEG_FRAMING_CORPUS").expect("SKEG_FRAMING_CORPUS");
    let out = std::env::var("SKEG_FRAMING_OUT").expect("SKEG_FRAMING_OUT");
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(corpus).unwrap()).unwrap();
    assert!(!cases.is_empty(), "an empty corpus proves nothing");
    let observed: Vec<Value> = cases.iter().map(observe).collect();
    std::fs::write(out, serde_json::to_string_pretty(&observed).unwrap()).unwrap();
    println!("PH2-OBSERVED cases={}", observed.len());
}
