//! The adapter against the 0.8 server's grammar: CREATE in keywords, the
//! server's errors as it said them, INFO read as the Map it answers.
use bytes::BytesMut;
use skeg_resp3::{Frame, FrameDecoder, ProtoVersion, encode_frame};
use skeg_rigging::{IterVectors, TenantId};
use skeg_rigging_net::NetError;
use skeg_rigging_net_resp3::{Resp3Connection, Resp3Tenant, Resp3Writer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

struct Mock {
    endpoint: String,
    task: Option<thread::JoinHandle<Vec<Frame>>>,
}
impl Mock {
    fn new(replies: Vec<Frame>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        listener.set_nonblocking(true).unwrap();
        let task = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut stream: TcpStream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(5))
                    }
                    result => panic!("mock accept failed: {result:?}"),
                }
            };
            // An accepted socket inherits the listener's non-blocking mode on
            // some platforms; the reads below wait, under their timeout.
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut decoder = FrameDecoder::new();
            let mut observed = Vec::new();
            let hello = Frame::Map(vec![(Frame::Simple("proto".into()), Frame::Integer(3))]);
            for reply in std::iter::once(hello).chain(replies) {
                let command = loop {
                    if let Some(frame) = decoder.decode().unwrap() {
                        break frame;
                    }
                    let mut bytes = [0; 4096];
                    let n = stream.read(&mut bytes).unwrap();
                    if n == 0 {
                        return observed;
                    }
                    decoder.feed(&bytes[..n]);
                };
                observed.push(command);
                let mut encoded = BytesMut::new();
                encode_frame(&reply, ProtoVersion::Resp3, &mut encoded);
                stream.write_all(&encoded).unwrap();
            }
            observed
        });
        Self {
            endpoint,
            task: Some(task),
        }
    }
    fn finish(&mut self) -> Vec<Frame> {
        self.task.take().unwrap().join().unwrap()
    }
}
impl Drop for Mock {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}
fn words(frame: &Frame) -> Vec<String> {
    let Frame::Array(items) = frame else {
        panic!("request is not an array")
    };
    items
        .iter()
        .map(|x| match x {
            Frame::Bulk(bytes) => String::from_utf8(bytes.to_vec()).unwrap(),
            _ => panic!("command argument is not bulk"),
        })
        .collect()
}
#[test]
fn create_error_is_not_hidden_by_ensure() {
    let mut mock = Mock::new(vec![Frame::Error("ERR deliberately-refused-create".into())]);
    let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
    let result = Resp3Writer::ensure(connection, 4, "idx");
    let refused = matches!(&result,Err(NetError::Remote(message)) if message.contains("deliberately-refused-create"));
    drop(result);
    let observed = mock.finish();
    assert_eq!(words(&observed[1])[0], "SKEG.VINDEX.CREATE");
    assert!(refused, "CREATE refusal was hidden");
}
#[test]
fn create_uses_keywords_instead_of_obsolete_positionals() {
    let info = Frame::Map(vec![
        (Frame::Simple("dim".into()), Frame::Integer(4)),
        (Frame::Simple("count".into()), Frame::Integer(0)),
        (Frame::Simple("kind".into()), Frame::Simple("f32".into())),
        (
            Frame::Simple("backend".into()),
            Frame::Simple("flat".into()),
        ),
        (
            Frame::Simple("persistence".into()),
            Frame::Simple("ephemeral".into()),
        ),
    ]);
    let mut mock = Mock::new(vec![Frame::Simple("OK".into()), info]);
    let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
    let result = Resp3Writer::ensure(connection, 4, "idx");
    let success = result.is_ok();
    drop(result);
    let observed = mock.finish();
    assert!(success);
    let request = words(&observed[1]);
    let expected: Vec<String> = [
        "SKEG.VINDEX.CREATE",
        "idx",
        "4",
        "KIND",
        "f32",
        "BACKEND",
        "flat",
        "PERSISTENCE",
        "ephemeral",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let mut with_exists = expected.clone();
    with_exists.push("IFNOTEXISTS".into());
    assert!(
        request == expected || request == with_exists,
        "invalid CREATE grammar: {request:?}"
    );
    if request == with_exists {
        assert_eq!(
            observed.len(),
            3,
            "IFNOTEXISTS must validate the existing index through INFO"
        );
        assert_eq!(words(&observed[2]), ["SKEG.VINDEX.INFO", "idx"]);
    }
}
#[test]
fn open_reads_the_info_map_of_the_named_index() {
    let info = Frame::Map(vec![
        (Frame::Simple("dim".into()), Frame::Integer(4)),
        (Frame::Simple("count".into()), Frame::Integer(7)),
    ]);
    let mut mock = Mock::new(vec![info]);
    let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
    let result = Resp3Tenant::from_connection(connection, TenantId([1; 16]), "idx");
    let observed = mock.finish();
    assert_eq!(words(&observed[1]), ["SKEG.VINDEX.INFO", "idx"]);
    let tenant = result.expect("valid INFO map was not accepted");
    assert_eq!(tenant.embedding_dim(), 4);
    assert_eq!(tenant.record_count(), 7);
}

#[test]
fn malformed_info_never_becomes_default_metadata() {
    for (reply, field) in [
        Frame::Map(vec![(Frame::Simple("dim".into()), Frame::Integer(4))]),
        Frame::Map(vec![
            (Frame::Simple("dim".into()), Frame::Integer(-1)),
            (Frame::Simple("count".into()), Frame::Integer(7)),
        ]),
        Frame::Map(vec![
            (Frame::Simple("dim".into()), Frame::Integer(4)),
            (Frame::Simple("count".into()), Frame::Integer(-1)),
        ]),
        Frame::Map(vec![
            (
                Frame::Simple("dim".into()),
                Frame::Integer(i64::from(u32::MAX) + 1),
            ),
            (Frame::Simple("count".into()), Frame::Integer(7)),
        ]),
    ]
    .into_iter()
    .zip(["count", "dim", "count", "dim"])
    {
        let mut mock = Mock::new(vec![reply]);
        let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
        let result = Resp3Tenant::from_connection(connection, TenantId([1; 16]), "idx");
        let refused = matches!(&result, Err(NetError::Protocol(message))
            if message.contains("INFO") && message.contains(field)
            && !message.contains("connection closed") && !message.contains("mid-frame"));
        drop(result);
        let observed = mock.finish();
        assert_eq!(words(&observed[1]), ["SKEG.VINDEX.INFO", "idx"]);
        assert!(
            refused,
            "malformed INFO did not produce a field-specific protocol refusal: {field}"
        );
    }
}
#[test]
fn missing_index_info_preserves_the_remote_error() {
    let mut mock = Mock::new(vec![Frame::Error("ERR vindex 'idx' not found".into())]);
    let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
    let result = Resp3Tenant::from_connection(connection, TenantId([1; 16]), "idx");
    let refused = matches!(&result,Err(NetError::Remote(message)) if message.contains("not found"));
    drop(result);
    let observed = mock.finish();
    assert_eq!(words(&observed[1]), ["SKEG.VINDEX.INFO", "idx"]);
    assert!(refused, "missing index did not preserve Remote error");
}

#[test]
fn an_existing_index_of_another_dim_is_refused() {
    let info = Frame::Map(vec![
        (Frame::Simple("dim".into()), Frame::Integer(8)),
        (Frame::Simple("count".into()), Frame::Integer(3)),
        (Frame::Simple("kind".into()), Frame::Simple("f32".into())),
    ]);
    let mut mock = Mock::new(vec![Frame::Simple("OK".into()), info]);
    let connection = Resp3Connection::connect(&mock.endpoint, None).unwrap();
    let result = Resp3Writer::ensure(connection, 4, "idx");
    let refused = matches!(&result, Err(NetError::Protocol(message)) if message.contains("dim 8"));
    drop(result);
    let observed = mock.finish();
    assert_eq!(words(&observed[2]), ["SKEG.VINDEX.INFO", "idx"]);
    assert!(refused, "an index of another dimension was taken as the one asked for");
}
