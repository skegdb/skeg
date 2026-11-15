// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Native frame flags against the real listener: every operation and bit refused
//! before dispatch unless the operation implements it, `NO_REPLY` honoured where it is.
use bytes::Bytes;
use skeg_proto::*;
use skeg_server::Server;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

struct Conn(TcpStream);
impl Conn {
    fn new(addr: SocketAddr) -> Self {
        let socket = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        Self(socket)
    }
    fn send(&mut self, bytes: &[u8]) {
        self.0.write_all(bytes).unwrap();
    }
    fn recv(&mut self, req_id: u64) -> Frame {
        let mut header = [0u8; HEADER_LEN];
        self.0
            .read_exact(&mut header)
            .expect("complete response header");
        assert_eq!(u16::from_le_bytes(header[..2].try_into().unwrap()), MAGIC);
        assert!(matches!(header[2], VERSION_V1 | VERSION_V2));
        let length = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        assert!(length <= 65536, "unexpected fixture response size");
        let mut bytes = bytes::BytesMut::from(header.as_slice());
        bytes.resize(HEADER_LEN + length, 0);
        self.0.read_exact(&mut bytes[HEADER_LEN..]).unwrap();
        let frame = FrameParser::new().feed(&mut bytes).unwrap().unwrap();
        assert!(bytes.is_empty());
        assert_eq!(
            frame.header.req_id, req_id,
            "wrong response correlation or unexpected NO_REPLY response"
        );
        frame
    }
    fn call(&mut self, bytes: &[u8], req_id: u64) -> Frame {
        self.send(bytes);
        self.recv(req_id)
    }
}
fn payload(bytes: Bytes) -> Vec<u8> {
    bytes[HEADER_LEN..].to_vec()
}
fn request(version: u8, op: Op, raw: u32, req_id: u64, payload: &[u8]) -> Vec<u8> {
    // Write the raw bits into the actual wire header. Do not use from_bits_truncate.
    let mut bytes = encode_frame_versioned(version, op, Flags::empty(), req_id, payload).to_vec();
    bytes[4..8].copy_from_slice(&raw.to_le_bytes());
    bytes
}
fn body(version: u8, op: Op) -> Vec<u8> {
    match op {
        Op::Get | Op::Del => payload(encode_get(0, b"present")),
        Op::Set => payload(encode_set(0, b"present", b"changed", Flags::empty())),
        Op::Mget => payload(encode_mget(0, &[b"present"])),
        Op::VindexCreate => {
            if version == VERSION_V1 {
                payload(encode_vindex_create_v1(0, "new-index", 4, 1, 1))
            } else {
                payload(encode_vindex_create_v2(0, "new-index", 4, 1, 1, 1))
            }
        }
        Op::VindexDrop => payload(encode_vindex_drop(0, "idx")),
        Op::Vset => payload(encode_vset(
            0,
            "idx",
            1,
            &[0.0, 1.0, 0.0, 0.0],
            Flags::empty(),
        )),
        Op::Vget | Op::Vdel => payload(encode_vget(0, "idx", 1)),
        Op::Vsearch => payload(encode_vsearch(0, "idx", 1, &[1.0, 0.0, 0.0, 0.0])),
        // Empty payload is valid for control/list ops. The remaining ops have
        // no implemented payload decoder: flags still must be rejected first.
        _ => Vec::new(),
    }
}
fn invalid_flags(reply: &Frame, case: &str) {
    assert_eq!(
        reply.header.op,
        Op::Err,
        "unsupported flags were executed: {case}"
    );
    let error = decode_err_response(&reply.payload).expect("typed error response");
    assert_eq!(error.code, Some(ErrCode::InvalidRequest));
    assert!(
        error.message.to_ascii_lowercase().contains("flag"),
        "wrong refusal precedence: {error:?}"
    );
}
fn snapshot(c: &mut Conn, req: &mut u64, version: u8) -> Vec<(Op, Bytes)> {
    [
        encode_get(0, b"present"),
        encode_get(0, b"absent"),
        encode_vget(0, "idx", 1),
        encode_vget(0, "idx", 2),
        encode_vindex_list(0),
    ]
    .into_iter()
    .map(|encoded| {
        *req += 1;
        let mut bytes = encoded.to_vec();
        bytes[2] = version;
        bytes[8..16].copy_from_slice(&req.to_le_bytes());
        let reply = c.call(&bytes, *req);
        (reply.header.op, reply.payload)
    })
    .collect()
}

fn zero_ok(c: &mut Conn, req: &mut u64, version: u8, op: Op, p: &[u8]) {
    *req += 1;
    let reply = c.call(&request(version, op, 0, *req, p), *req);
    assert_eq!(
        reply.header.op,
        Op::Ok,
        "zero-flag positive failed: {version}, {op:?}"
    );
}
fn zero_smoke(c: &mut Conn, req: &mut u64, version: u8) {
    for op in [
        Op::Get,
        Op::Mget,
        Op::Vget,
        Op::Vsearch,
        Op::VindexList,
        Op::Ping,
        Op::Stats,
        Op::Shards,
    ] {
        zero_ok(c, req, version, op, &body(version, op));
    }
    zero_ok(
        c,
        req,
        version,
        Op::Set,
        &payload(encode_set(0, b"zero-temp", b"value", Flags::empty())),
    );
    zero_ok(
        c,
        req,
        version,
        Op::Del,
        &payload(encode_del(0, b"zero-temp")),
    );
    zero_ok(
        c,
        req,
        version,
        Op::Vset,
        &payload(encode_vset(
            0,
            "idx",
            2,
            &[0.0, 1.0, 0.0, 0.0],
            Flags::empty(),
        )),
    );
    zero_ok(
        c,
        req,
        version,
        Op::Vdel,
        &payload(encode_vdel(0, "idx", 2)),
    );
    zero_ok(
        c,
        req,
        version,
        Op::VindexCreate,
        &body(version, Op::VindexCreate),
    );
    zero_ok(
        c,
        req,
        version,
        Op::VindexDrop,
        &payload(encode_vindex_drop(0, "new-index")),
    );
    *req += 1;
    let hello = c.call(&request(version, Op::NativeHello, 0, *req, &[]), *req);
    if version == VERSION_V2 {
        assert_eq!(hello.header.op, Op::Ok);
    } else {
        assert_eq!(hello.header.op, Op::Err);
        assert!(
            decode_err_response(&hello.payload)
                .unwrap()
                .message
                .contains("version 2")
        );
    }
}

fn scenarios(addr: SocketAddr) {
    let mut c = Conn::new(addr);
    let mut req = 100u64;
    let seed = c.call(
        &encode_set(req, b"present", b"original", Flags::empty()),
        req,
    );
    assert_eq!(seed.header.op, Op::Ok);
    let baseline = snapshot(&mut c, &mut req, VERSION_V1);
    // The fixture must contain readable state before a rejection can protect it.
    assert_eq!(baseline[0].0, Op::Ok);
    assert_eq!(
        decode_value_response(&baseline[0].1),
        Some(Bytes::from_static(b"original"))
    );
    assert_eq!(baseline[2].0, Op::Ok);

    for version in [VERSION_V1, VERSION_V2] {
        for byte in 0..=u8::MAX {
            let Some(op) = Op::from_u8(byte) else {
                continue;
            };
            for bit in 0..8 {
                let raw = 1u32 << bit;
                if matches!(op, Op::Set | Op::Vset) && raw == Flags::NO_REPLY.bits() {
                    continue;
                }
                req += 1;
                let reply = c.call(&request(version, op, raw, req, &body(version, op)), req);
                invalid_flags(&reply, &format!("version={version}, op={op:?}, bit={bit}"));
                assert_eq!(
                    snapshot(&mut c, &mut req, version),
                    baseline,
                    "a refused flag changed data: version={version}, op={op:?}, bit={bit}"
                );
            }
        }
        // Cross-bit combinations, with existing and absent records. NX/XX are
        // unsupported, rather than conditions that might silently be ignored.
        for key in [b"present".as_slice(), b"absent".as_slice()] {
            for flags in [
                Flags::SET_NX,
                Flags::SET_XX,
                Flags::SET_NX | Flags::SET_XX,
                Flags::NO_REPLY | Flags::SET_NX,
            ] {
                req += 1;
                let p = payload(encode_set(0, key, b"changed", Flags::empty()));
                let reply = c.call(&request(version, Op::Set, flags.bits(), req, &p), req);
                invalid_flags(
                    &reply,
                    &format!("version={version}, SET {key:?}, flags={flags:?}"),
                );
                assert_eq!(
                    snapshot(&mut c, &mut req, version),
                    baseline,
                    "refused conditional SET changed data"
                );
            }
        }
        for id in [1u64, 2] {
            for flags in [
                Flags::SET_NX,
                Flags::SET_XX,
                Flags::SET_NX | Flags::SET_XX,
                Flags::NO_REPLY | Flags::SET_NX,
            ] {
                req += 1;
                let p = payload(encode_vset(
                    0,
                    "idx",
                    id,
                    &[0.0, 1.0, 0.0, 0.0],
                    Flags::empty(),
                ));
                let reply = c.call(&request(version, Op::Vset, flags.bits(), req, &p), req);
                invalid_flags(
                    &reply,
                    &format!("version={version}, VSET id={id}, flags={flags:?}"),
                );
                assert_eq!(
                    snapshot(&mut c, &mut req, version),
                    baseline,
                    "refused conditional VSET changed data"
                );
            }
        }
        // Successful NO_REPLY writes must both mutate and stay silent.
        // Change the data first: writing the original bytes again would let a
        // mutant that skips the write entirely pass this control.
        for op in [Op::Set, Op::Vset] {
            let changed = if op == Op::Set {
                payload(encode_set(0, b"present", b"no-reply-write", Flags::empty()))
            } else {
                payload(encode_vset(
                    0,
                    "idx",
                    1,
                    &[0.0, 1.0, 0.0, 0.0],
                    Flags::empty(),
                ))
            };
            req += 1;
            c.send(&request(version, op, Flags::NO_REPLY.bits(), req, &changed));
            req += 1;
            c.send(&request(version, Op::Ping, 0, req, &[]));
            assert_eq!(c.recv(req).header.op, Op::Ok);
            let changed_state = snapshot(&mut c, &mut req, version);
            if op == Op::Set {
                assert_eq!(
                    decode_value_response(&changed_state[0].1),
                    Some(Bytes::from_static(b"no-reply-write"))
                );
            } else {
                assert_eq!(changed_state[2].0, Op::Ok);
                assert_ne!(
                    changed_state[2].1, baseline[2].1,
                    "NO_REPLY VSET did not write"
                );
            }
            let original = if op == Op::Set {
                payload(encode_set(0, b"present", b"original", Flags::empty()))
            } else {
                payload(encode_vset(
                    0,
                    "idx",
                    1,
                    &[1.0, 0.0, 0.0, 0.0],
                    Flags::empty(),
                ))
            };
            req += 1;
            let restored = c.call(&request(version, op, 0, req, &original), req);
            assert_eq!(
                restored.header.op,
                Op::Ok,
                "zero-flag positive write failed"
            );
            assert_eq!(snapshot(&mut c, &mut req, version), baseline);
        }
        // InvalidFlags is already a HEADER parse error. The current listener
        // closes without a response; it must not turn the raw bit into flags=0.
        let mut bad = Conn::new(addr);
        req += 1;
        bad.send(&request(
            version,
            Op::Set,
            1 << 31,
            req,
            &body(version, Op::Set),
        ));
        let mut byte = [0];
        match bad.0.read(&mut byte) {
            Ok(0) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                ) => {}
            outcome => panic!("unknown bits did not close the connection: {outcome:?}"),
        }
        assert_eq!(
            snapshot(&mut c, &mut req, version),
            baseline,
            "unknown flags executed SET"
        );
        // The validator must not implement an operation that was unavailable.
        for op in [Op::Mset, Op::Exists, Op::Mexists, Op::Flush] {
            req += 1;
            let reply = c.call(&request(version, op, 0, req, &[]), req);
            assert_eq!(reply.header.op, Op::Err);
            let error = decode_err_response(&reply.payload).unwrap();
            assert!(error.message.contains("not implemented"));
        }
        zero_smoke(&mut c, &mut req, version);
        assert_eq!(
            snapshot(&mut c, &mut req, version),
            baseline,
            "zero-flag smoke did not restore the fixture"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_native_flags_refuse_before_effects_and_supported_no_reply_stays_silent() {
    let dir = tempfile::tempdir().unwrap();
    // Stats and Shards are among the zero-flag positives: the local operator's.
    let server = Server::bind_with_shards("127.0.0.1:0", dir.path(), 1, 1)
        .await
        .unwrap()
        .with_admin_channel(skeg_server::AdminChannel::Loopback);
    server.shards().vindex_create("idx", 4, 1, 1).await.unwrap();
    server
        .shards()
        .vset("idx", 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
        .await
        .unwrap();
    let addr = server.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let mut task = tokio::spawn(server.run_until(async move {
        let _ = stopped.await;
        Ok(())
    }));
    let outcome = tokio::task::spawn_blocking(move || scenarios(addr)).await;
    let _ = stop.send(());
    let shutdown = tokio::time::timeout(Duration::from_secs(20), &mut task).await;
    if shutdown.is_err() {
        task.abort();
        let _ = task.await;
        panic!("native listener did not drain");
    }
    assert!(
        matches!(shutdown, Ok(Ok(Ok(())))),
        "native listener failed: {shutdown:?}"
    );
    outcome.expect("native flag scenario failed");
}
