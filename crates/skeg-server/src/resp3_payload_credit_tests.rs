// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A payload reply is owned by its write: its payloads' credit is given back
//! only after their bytes, however the write ends; its encoding is admitted
//! for the buffer it allocates before that buffer exists; and a reply the
//! class cannot cover is refused within the connection's idle buffer, not
//! written.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::{Bytes, BytesMut};
use skeg_resp3::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{REPLY_READY, Reply, flush_answer};
use crate::memory::MemoryGovernor;

#[derive(Debug)]
struct Room(AtomicU64);

impl crate::memory::MemorySource for Room {
    fn headroom(&self) -> crate::memory::Headroom {
        crate::memory::Headroom::Known(self.0.load(Ordering::Relaxed))
    }
}

fn governor() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::new(Arc::new(Room(AtomicU64::new(1 << 40))), None, Some(0)).unwrap())
}

/// An ingress class of `cap` on `governor`.
fn ingress_on(governor: Arc<MemoryGovernor>, cap: u64) -> Arc<crate::ingress::IngressBudget> {
    Arc::new(crate::ingress::IngressBudget::new(
        governor,
        None,
        Some(cap),
        None,
        u64::from(u32::MAX),
    ))
}

/// An ingress class on a governor of its own, so that what the payload
/// credit holds is read off the payload's governor alone.
fn ingress(cap: u64) -> Arc<crate::ingress::IngressBudget> {
    ingress_on(governor(), cap)
}

/// A payload's buffer that records, as it is freed, what `governor` still
/// holds at that moment.
struct Tracker {
    data: Vec<u8>,
    governor: Arc<MemoryGovernor>,
    held_at_free: Arc<AtomicU64>,
}

impl AsRef<[u8]> for Tracker {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl Drop for Tracker {
    fn drop(&mut self) {
        self.held_at_free
            .store(self.governor.reserved_bytes(), Ordering::SeqCst);
    }
}

/// A reply holding one payload of `bytes` on `payloads`' credit, the
/// payload's buffer tracked. Returns the reply and what the governor held
/// when that buffer was freed (`u64::MAX` until then).
fn tracked_reply(payloads: &Arc<MemoryGovernor>, bytes: usize) -> (Reply, Arc<AtomicU64>) {
    let held_at_free = Arc::new(AtomicU64::new(u64::MAX));
    let credit = payloads.try_reserve(bytes as u64).unwrap();
    let tracker = Tracker {
        data: vec![7u8; bytes],
        governor: Arc::clone(payloads),
        held_at_free: Arc::clone(&held_at_free),
    };
    let payload = crate::shard::charged(Bytes::from_owner(tracker), credit);
    let frame = Frame::Array(vec![
        Frame::Bulk(Bytes::from_static(b"1")),
        Frame::Double(1.0),
        Frame::Bulk(payload),
    ]);
    (
        Reply {
            frame,
            overhead: None,
        },
        held_at_free,
    )
}

#[tokio::test]
async fn a_payload_reply_gives_its_credit_back_only_after_its_bytes() {
    const BYTES: usize = 256 << 10;
    let payloads = governor();
    let class = ingress(64 << 20);
    let mut out = BytesMut::with_capacity(4096);

    // Written.
    let mut conn = class.try_accept().unwrap();
    let (reply, freed) = tracked_reply(&payloads, BYTES);
    let mut sink: Vec<u8> = Vec::new();
    assert!(
        flush_answer(
            &mut sink,
            &mut out,
            reply,
            skeg_resp3::ProtoVersion::Resp3,
            &mut conn,
            4096
        )
        .await
    );
    let written = freed.load(Ordering::SeqCst);

    // Failed: the client gone before the write.
    let (reply, freed) = tracked_reply(&payloads, BYTES);
    let (client, mut server) = tokio::io::duplex(4096);
    drop(client);
    assert!(
        !flush_answer(
            &mut server,
            &mut out,
            reply,
            skeg_resp3::ProtoVersion::Resp3,
            &mut conn,
            4096
        )
        .await
    );
    let failed = freed.load(Ordering::SeqCst);

    // Cancelled: the write dropped while the client does not read.
    let (reply, freed) = tracked_reply(&payloads, BYTES);
    let (_client, mut server) = tokio::io::duplex(4096);
    {
        let mut write = Box::pin(flush_answer(
            &mut server,
            &mut out,
            reply,
            skeg_resp3::ProtoVersion::Resp3,
            &mut conn,
            4096,
        ));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut write)
                .await
                .is_err(),
            "the write finished into a full pipe"
        );
    }
    let cancelled = freed.load(Ordering::SeqCst);

    for (how, held) in [
        ("written", written),
        ("failed", failed),
        ("cancelled", cancelled),
    ] {
        assert_ne!(
            held,
            u64::MAX,
            "{how}: the payload's bytes were never freed"
        );
        assert!(
            held >= BYTES as u64,
            "{how}: the payload's credit was given back before its bytes: {held} held at their free"
        );
    }
    assert_eq!(payloads.reserved_bytes(), 0, "a reply's credit outlived it");
}

#[tokio::test]
async fn a_payload_reply_holds_its_credit_while_the_client_does_not_read() {
    let payloads = governor();
    let class = ingress(64 << 20);
    let mut conn = class.try_accept().unwrap();
    let (client, mut server) = tokio::io::duplex(4096);
    let (reply, _) = tracked_reply(&payloads, 256 << 10);
    let mut out = BytesMut::with_capacity(4096);
    let mut write = Box::pin(flush_answer(
        &mut server,
        &mut out,
        reply,
        skeg_resp3::ProtoVersion::Resp3,
        &mut conn,
        4096,
    ));
    // The duplex holds 4 KiB and nobody reads it: the write cannot finish.
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut write)
            .await
            .is_err(),
        "the write finished into a full pipe"
    );
    let held = payloads.reserved_bytes();
    drop(client);
    assert!(!write.await, "a write to a closed client succeeded");
    assert!(
        held >= 256 << 10,
        "the reply's credit was let go before it was written: {held}"
    );
}

#[tokio::test]
async fn a_disconnected_client_gives_the_credit_back() {
    let payloads = governor();
    let class = ingress(64 << 20);
    let mut conn = class.try_accept().unwrap();
    let (client, mut server) = tokio::io::duplex(4096);
    let (reply, _) = tracked_reply(&payloads, 256 << 10);
    let mut out = BytesMut::with_capacity(4096);
    let mut write = Box::pin(flush_answer(
        &mut server,
        &mut out,
        reply,
        skeg_resp3::ProtoVersion::Resp3,
        &mut conn,
        4096,
    ));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut write)
            .await
            .is_err(),
        "the write finished into a full pipe"
    );
    drop(client);
    assert!(!write.await, "a write to a closed client succeeded");
    assert_eq!(
        payloads.reserved_bytes(),
        0,
        "a failed write kept the reply's credit"
    );
}

#[tokio::test]
async fn a_payload_reply_the_class_cannot_encode_is_refused_not_written() {
    let payloads = governor();
    let class = ingress(crate::ingress::CHUNK_BYTES);
    let mut conn = class.try_accept().unwrap();
    let (reply, _) = tracked_reply(&payloads, 2 << 20);
    let mut out = BytesMut::with_capacity(4096);
    let idle = out.capacity();
    let mut sink: Vec<u8> = Vec::new();
    flush_answer(
        &mut sink,
        &mut out,
        reply,
        skeg_resp3::ProtoVersion::Resp3,
        &mut conn,
        4096,
    )
    .await;
    assert!(
        sink.len() < 1 << 20,
        "a payload reply the class could not cover was written: {} bytes",
        sink.len()
    );
    assert!(
        sink.starts_with(b"-"),
        "the refusal is not an error: {:?}",
        String::from_utf8_lossy(&sink[..sink.len().min(64)])
    );
    assert!(
        out.capacity() <= idle,
        "the error grew the idle buffer: {} > {idle}",
        out.capacity()
    );
    assert_eq!(
        payloads.reserved_bytes(),
        0,
        "a refused reply kept its credit"
    );
}

/// In a child, under a process watch on one governor for the payloads and
/// the class: `measure` runs after `out` was grown by an earlier reply and
/// prints the deficit it saw.
fn watched_encoding(
    test: &str,
    measure: impl FnOnce(
        &tokio::runtime::Runtime,
        &Arc<MemoryGovernor>,
        &mut crate::ingress::ConnectionBudget,
        &mut BytesMut,
    ),
) {
    if crate::convert::alone_in_a_child(test) {
        return;
    }
    let governor = governor();
    let class = ingress_on(Arc::clone(&governor), 64 << 20);
    let mut conn = class.try_accept().unwrap();
    // An earlier reply's buffer, given back to its idle size the way every
    // reply's is.
    let mut out = BytesMut::with_capacity(512 << 10);
    out.clear();
    super::trim_idle(&mut out);
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    measure(&rt, &governor, &mut conn, &mut out);
    let seen = watch.finish();
    println!("ENCODE-WATCH deficit={}", seen.deficit);
    assert_eq!(
        seen.deficit, 0,
        "the encoding allocated past its credit: deficit {}",
        seen.deficit
    );
}

#[test]
fn a_payload_reply_encodes_within_its_reserved_capacity() {
    watched_encoding(
        "resp3_handler::payload_credit_tests::a_payload_reply_encodes_within_its_reserved_capacity",
        |rt, governor, conn, out| {
            rt.block_on(async {
                // The payload is read inside the watch, on its credit, as a
                // search reads it; the sink's own room is charged before it
                // exists.
                let (reply, _) = tracked_reply(governor, 300 << 10);
                let reserve = governor.try_reserve(1 << 20).unwrap();
                let mut sink: Vec<u8> = Vec::with_capacity(1 << 20);
                assert!(
                    flush_answer(
                        &mut sink,
                        out,
                        reply,
                        skeg_resp3::ProtoVersion::Resp3,
                        conn,
                        4096
                    )
                    .await
                );
                drop(sink);
                drop(reserve);
            });
        },
    );
}

/// Control on the watch: a buffer that grows as it is encoded into, charged
/// for the content bound only, is seen allocating past its credit - the
/// watch measures capacity, not wire length.
#[test]
fn an_unsized_encoding_overshoots_its_content_bound() {
    let test =
        "resp3_handler::payload_credit_tests::an_unsized_encoding_overshoots_its_content_bound";
    if std::env::var_os(crate::convert::ALONE).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([test, "--exact", "--nocapture", "--test-threads=1"])
            .env(crate::convert::ALONE, "1");
        let (_, out, err, _) = crate::test_child::run_within(child, crate::convert::ALONE_LIMIT);
        let deficit: i64 = out
            .lines()
            .find_map(|l| {
                l.split_once("ENCODE-WATCH deficit=")
                    .map(|(_, d)| d.trim().parse().unwrap())
            })
            .unwrap_or_else(|| panic!("no measure\n{out}\n{err}"));
        assert!(
            deficit > 0,
            "the watch saw no overshoot: it does not measure capacity"
        );
        return;
    }
    let governor = governor();
    let frame = Frame::Array(vec![Frame::Bulk(Bytes::from(vec![7u8; 300 << 10]))]);
    let bound = super::frame_upper_bound(&frame) as u64;
    let mut out = BytesMut::with_capacity(4096);
    let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
    let charge = governor.try_reserve(bound).unwrap();
    super::encode_frame(&frame, skeg_resp3::ProtoVersion::Resp3, &mut out);
    let seen = watch.finish();
    drop(charge);
    println!("ENCODE-WATCH deficit={}", seen.deficit);
}

fn command(args: &[&[u8]]) -> Vec<u8> {
    let mut b = format!("*{}\r\n", args.len()).into_bytes();
    for a in args {
        b.extend_from_slice(format!("${}\r\n", a.len()).as_bytes());
        b.extend_from_slice(a);
        b.extend_from_slice(b"\r\n");
    }
    b
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_queued_payload_reply_holds_its_credit_behind_a_slow_command() {
    use crate::failpoint::{SearchFailpoint, arm_search_gate_at, release_search_gate_at};
    let dir = tempfile::TempDir::new().unwrap();
    let payloads = governor();
    let shards = crate::shard::ShardSet::open_full_with_memory(
        dir.path(),
        1,
        false,
        skeg_vector::QuantKind::Int8,
        0,
        false,
        false,
        Arc::clone(&payloads),
    )
    .unwrap();
    let q = [1.0f32, 0.0, 0.0, 0.0];
    for name in ["credit-slow", "credit-queued"] {
        shards.vindex_create(name, 4, 0, 0).await.unwrap();
    }
    shards
        .vset("credit-slow", 1, q.to_vec(), 0, None, None)
        .await
        .unwrap();
    shards
        .vset(
            "credit-queued",
            2,
            q.to_vec(),
            0,
            None,
            Some(Bytes::from(vec![2u8; 48 << 10])),
        )
        .await
        .unwrap();
    for name in ["credit-slow", "credit-queued"] {
        shards
            .vsearch(name, q.to_vec(), 1, 0, 0, false, None)
            .await
            .unwrap();
    }
    let base = payloads.reserved_bytes();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key: Arc<str> = Arc::from("credit-queued-connection");
    let class = ingress(64 << 20);
    let server = {
        let (shards, key) = (shards.clone(), Arc::clone(&key));
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let conn = class.try_accept().unwrap();
            super::handle_connection_resp3(
                stream,
                shards,
                None,
                conn,
                key,
                crate::AdminChannel::default(),
            )
            .await;
        })
    };
    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    let vector: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "credit-slow");
    let mut pipelined = command(&[b"SKEG.VSEARCH", b"credit-slow", b"1", b"0", &vector]);
    pipelined.extend(command(&[
        b"SKEG.VSEARCH",
        b"credit-queued",
        b"1",
        b"0",
        &vector,
        b"WITHPAYLOAD",
    ]));
    client.write_all(&pipelined).await.unwrap();
    // The second reply is ready while the first is held: it waits in the queue.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !REPLY_READY.lock().iter().any(|k| **k == *key) {
        assert!(
            std::time::Instant::now() < deadline,
            "the payload search never finished"
        );
        tokio::task::yield_now().await;
    }
    let queued = payloads.reserved_bytes();
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "credit-slow");
    let mut got = Vec::new();
    let mut buf = vec![0u8; 64 << 10];
    while got.len() < 48 << 10 {
        let n = tokio::time::timeout(std::time::Duration::from_secs(10), client.read(&mut buf))
            .await
            .expect("both replies")
            .unwrap();
        assert!(n > 0, "the connection closed before both replies");
        got.extend_from_slice(&buf[..n]);
    }
    drop(client);
    let _ = server.await;
    assert!(
        queued >= base + (48 << 10),
        "the queued reply holds no credit: {queued} over a baseline of {base}"
    );
}

/// A WITHPAYLOAD search whose hits are answered but whose frame nodes the
/// governor refuses: the reply is refused whole, and the hits it had are
/// freed while their containers' credit is still held: at each payload
/// freed, past the payloads not yet freed, the governor still holds at
/// least the answer's own entries. The room is set, from a first identical
/// search, to what the answer holds plus half the frame's nodes. The
/// answer's credit varies by the read tasks' room (a few tens of KiB, taken
/// only when the reads go overlapped); 2048 hits make half the nodes far
/// larger than that, so every earlier credit fits and the nodes do not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_payload_reply_refused_its_frame_nodes_frees_the_hits_before_their_credit() {
    const LEN: usize = 77;
    const ROWS: u64 = 2048;
    let dir = tempfile::TempDir::new().unwrap();
    let room = Arc::new(Room(AtomicU64::new(1 << 40)));
    let payloads = Arc::new(MemoryGovernor::new(room.clone(), None, Some(0)).unwrap());
    let name = "credit-nodes";
    {
        let shards = crate::shard::ShardSet::open_full_with_memory(
            dir.path(),
            1,
            false,
            skeg_vector::QuantKind::Int8,
            0,
            false,
            false,
            Arc::clone(&payloads),
        )
        .unwrap();
        shards.vindex_create(name, 4, 1, 1).await.unwrap();
        for i in 0..ROWS {
            shards
                .vset(
                    name,
                    9100 + i,
                    vec![1.0, i as f32 / ROWS as f32, 0.0, 0.0],
                    0,
                    None,
                    Some(Bytes::from(vec![5u8; LEN])),
                )
                .await
                .unwrap();
        }
        shards.shutdown().await.unwrap();
    }
    let shards = crate::shard::ShardSet::open_full_with_memory(
        dir.path(),
        1,
        false,
        skeg_vector::QuantKind::Int8,
        0,
        false,
        false,
        Arc::clone(&payloads),
    )
    .unwrap();
    let q = [1.0f32, 0.0, 0.0, 0.0];
    shards
        .vsearch(name, q.to_vec(), ROWS as usize, ROWS as u32, 0, false, None)
        .await
        .unwrap();
    // Read once with payloads, so that the measured search and the refused
    // one both find them in the cache and hold the same credit.
    drop(
        shards
            .vsearch_held(name, q.to_vec(), ROWS as usize, ROWS as u32, 0, true, None)
            .await
            .unwrap(),
    );
    let base = payloads.reserved_bytes();
    let (answered, overhead) = {
        let answer = shards
            .vsearch_held(name, q.to_vec(), ROWS as usize, ROWS as u32, 0, true, None)
            .await
            .unwrap();
        assert_eq!(
            answer.hits.len(),
            ROWS as usize,
            "fixture: every row answered"
        );
        (
            payloads.reserved_bytes(),
            answer
                .overhead
                .as_ref()
                .map_or(0, crate::memory::MemoryReservation::bytes),
        )
    };
    assert_eq!(
        payloads.reserved_bytes(),
        base,
        "fixture: the first answer gave its credit back"
    );
    let nodes = ROWS * (3 * std::mem::size_of::<Frame>() as u64 + super::FRAME_ID_TEXT)
        + 2 * std::mem::size_of::<Frame>() as u64;
    room.0.store(answered + nodes / 2, Ordering::Relaxed);
    let vector: Vec<u8> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
    let args: Vec<Bytes> = [
        &b"credit-nodes"[..],
        format!("{ROWS}").as_bytes(),
        format!("{ROWS}").as_bytes(),
        &vector,
        b"WITHPAYLOAD",
    ]
    .iter()
    .map(|a| Bytes::copy_from_slice(a))
    .collect();
    let ours =
        |(g, l, _): &&(usize, usize, u64)| *g == Arc::as_ptr(&payloads) as usize && *l == LEN;
    let before = crate::shard::CHARGED_DROPS
        .lock()
        .iter()
        .filter(ours)
        .count();
    let answered = super::skeg_vsearch_answer(&args, &shards, crate::tenant::TenantId::ZERO).await;
    room.0.store(1 << 40, Ordering::Relaxed);
    let refused = match answered {
        super::Answered::Plain(Frame::Error(e)) => e,
        other => panic!("fixture: the frame nodes were not refused: {other:?}"),
    };
    assert!(
        refused.contains("out of budget"),
        "fixture: refused for another reason: {refused}"
    );
    let freed: Vec<u64> = crate::shard::CHARGED_DROPS
        .lock()
        .iter()
        .filter(ours)
        .skip(before)
        .map(|(_, _, held)| *held)
        .collect();
    assert_eq!(
        freed.len(),
        ROWS as usize,
        "fixture: every payload freed once"
    );
    let entries = ROWS * std::mem::size_of::<(u64, f32, Option<Bytes>)>() as u64;
    assert!(
        overhead >= entries,
        "fixture: the answer's credit covers its entries ({overhead} < {entries})"
    );
    for (i, at) in freed.iter().enumerate() {
        let floor = base + entries + (ROWS - i as u64) * LEN as u64;
        assert!(
            *at >= floor,
            "a refused reply's hits outlived their containers' credit: {at} held at the {i}th, under {floor}"
        );
    }
    assert_eq!(
        payloads.reserved_bytes(),
        base,
        "a refused reply kept credit"
    );
}

/// The credit held once it stops changing: a reply can reach the client before
/// the server gives back what its request held.
async fn settled_credit(class: &crate::ingress::IngressBudget) -> u64 {
    let (mut held, mut same) = (class.held_bytes(), 0);
    while same < 20 {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let now = class.held_bytes();
        same = if now == held { same + 1 } else { 0 };
        held = now;
    }
    held
}

/// Replies to `requests` on one connection of a class of `cap`, and what the
/// class held before and after them.
async fn over_a_class(
    shards: &crate::shard::ShardSet,
    cap: u64,
    requests: &[Vec<u8>],
) -> (Vec<Frame>, u64, u64) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let class = ingress(cap);
    let server = {
        let (shards, class) = (shards.clone(), Arc::clone(&class));
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let conn = class.try_accept().unwrap();
            super::handle_connection_resp3(
                stream,
                shards,
                None,
                conn,
                Arc::from("vget-row-credit"),
                crate::AdminChannel::default(),
            )
            .await;
        })
    };
    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    // HELLO 3 first, so the replies are RESP3 frames.
    client.write_all(&command(&[b"HELLO", b"3"])).await.unwrap();
    let mut buf = BytesMut::new();
    let _hello = read_frame(&mut client, &mut buf).await;
    let before = settled_credit(&class).await;
    let mut replies = Vec::new();
    for r in requests {
        client.write_all(r).await.unwrap();
        replies.push(read_frame(&mut client, &mut buf).await);
    }
    let after = settled_credit(&class).await;
    drop(client);
    let _ = server.await;
    (replies, before, after)
}

async fn read_frame(client: &mut tokio::net::TcpStream, buf: &mut BytesMut) -> Frame {
    loop {
        if let Some((frame, used)) = skeg_resp3::parser::parse_frame(buf).unwrap() {
            let _ = buf.split_to(used);
            return frame;
        }
        let mut chunk = vec![0u8; 1 << 20];
        let n = tokio::time::timeout(std::time::Duration::from_secs(10), client.read(&mut chunk))
            .await
            .expect("a reply")
            .unwrap();
        assert!(n > 0, "the connection closed before the reply");
        buf.extend_from_slice(&chunk[..n]);
    }
}

/// WITHPAYLOAD is admitted for its whole bound before dispatch: refused
/// whole on a class too small, credit returned; whole on a large one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_whole_row_read_is_admitted_for_its_bound_before_it_runs() {
    use crate::failpoint::{
        SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
    };
    let dir = tempfile::TempDir::new().unwrap();
    let shards = crate::shard::ShardSet::open_full_with_memory(
        dir.path(),
        1,
        false,
        skeg_vector::QuantKind::Int8,
        0,
        false,
        false,
        governor(),
    )
    .unwrap();
    let name = "vget-row-credit";
    shards.vindex_create(name, 4, 0, 0).await.unwrap();
    let q = [1.0f32, 0.0, 0.0, 0.0];
    let payload = vec![b'p'; super::MAX_PAYLOAD_BYTES];
    shards
        .vset(
            name,
            1,
            q.to_vec(),
            0,
            None,
            Some(Bytes::from(payload.clone())),
        )
        .await
        .unwrap();
    let plain = command(&[b"SKEG.VGET", name.as_bytes(), b"1"]);
    let row = command(&[b"SKEG.VGET", name.as_bytes(), b"1", b"WITHPAYLOAD"]);
    // A class of 12 MiB, 3 MiB per connection: plain fits, WITHPAYLOAD not.
    // The gate stops a read that gets in: it is released as soon as it fires,
    // so that read ends and the test fails on the assertion below.
    arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let small = tokio::spawn({
        let (shards, requests) = (shards.clone(), [plain.clone(), row.clone()]);
        async move { over_a_class(&shards, 12 << 20, &requests).await }
    });
    let reached = loop {
        if fired_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name) {
            break true;
        }
        if small.is_finished() {
            break false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    };
    release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let (replies, before, after) = small.await.unwrap();
    assert!(
        !reached,
        "the refused read reached the shard: {:?}",
        replies[1]
    );
    assert!(
        matches!(replies[0], Frame::Bulk(ref b) if b.len() == 16),
        "{:?}",
        replies[0]
    );
    assert!(
        matches!(replies[1], Frame::Error(ref e) if e.starts_with("ERR [MEMORY]")),
        "{:?}",
        replies[1]
    );
    assert_eq!(
        after, before,
        "the refused read's credit was not given back"
    );

    let (replies, before, after) = over_a_class(&shards, 32 << 20, &[row]).await;
    let Frame::Array(fields) = &replies[0] else {
        panic!("{:?}", replies[0]);
    };
    assert_eq!(fields.len(), 4);
    assert!(matches!(fields[1], Frame::Bulk(ref b) if b[..] == payload[..]));
    assert_eq!(after, before);
}
