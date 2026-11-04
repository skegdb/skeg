// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Tiny HTTP exporter for `/metrics`.
//!
//! Runs on a dedicated thread that owns one `tiny_http::Server`. The
//! main process is never blocked; the exporter only reads the static
//! counters via [`crate::stats::dump_text`] when it gets a request.
//!
//! Opt-in: requires the `http` cargo feature. When the feature is off
//! this module is not compiled in at all.

use std::io::Cursor;
use std::net::SocketAddr;
use std::thread;

use tiny_http::{Header, Method, Response, Server};

use crate::stats;

/// Bind to `addr` and serve `/metrics` (and a small landing page on `/`).
///
/// This call blocks the calling thread. Callers that want it async should
/// pass it to a worker thread, e.g.:
///
/// ```ignore
/// std::thread::spawn(|| skeg_telemetry::http::serve_blocking("127.0.0.1:9090".parse().unwrap()));
/// ```
pub fn serve_blocking(addr: SocketAddr) -> std::io::Result<()> {
    serve(bind(addr)?)
}

/// Bind the listener where the caller can see the outcome: an occupied
/// port is an error here, and port 0 resolves to the port it became.
fn bind(addr: SocketAddr) -> std::io::Result<Server> {
    Server::http(addr).map_err(|e| std::io::Error::other(e.to_string()))
}

fn serve(server: Server) -> std::io::Result<()> {
    let ct_metrics = Header::from_bytes(&b"Content-Type"[..], &b"text/plain; version=0.0.4"[..])
        .expect("header is valid ASCII");
    let ct_html = Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..])
        .expect("header is valid ASCII");

    for request in server.incoming_requests() {
        let path = request.url().to_string();
        match (request.method(), path.as_str()) {
            (Method::Get, "/metrics") => {
                let body = stats::dump_text();
                let resp = Response::new(
                    200.into(),
                    vec![ct_metrics.clone()],
                    Cursor::new(body.into_bytes()),
                    None,
                    None,
                );
                let _ = request.respond(resp);
            }
            (Method::Get, "/") => {
                let resp = Response::from_string(LANDING).with_header(ct_html.clone());
                let _ = request.respond(resp);
            }
            _ => {
                let _ = request.respond(Response::from_string("404\n").with_status_code(404));
            }
        }
    }
    Ok(())
}

/// Bind `addr` on the calling thread, then serve it on a named thread.
///
/// Returns the address actually bound (port 0 resolved) and the join
/// handle. Binding here and not in the thread is the point: an occupied
/// port is an `Err` the caller sees, not one inside a handle nobody joins,
/// and the caller can announce a port that exists.
pub fn spawn(
    addr: SocketAddr,
) -> std::io::Result<(SocketAddr, thread::JoinHandle<std::io::Result<()>>)> {
    let server = bind(addr)?;
    let bound = match server.server_addr() {
        tiny_http::ListenAddr::IP(addr) => addr,
        #[cfg(unix)]
        tiny_http::ListenAddr::Unix(_) => unreachable!("bound from a SocketAddr"),
    };
    let handle = thread::Builder::new()
        .name("skeg-telemetry-http".into())
        .spawn(move || serve(server))?;
    Ok((bound, handle))
}

const LANDING: &str = r#"<!doctype html>
<html><head><title>skeg metrics</title></head>
<body style="font-family: ui-monospace, monospace; padding: 24px;">
<h2>skeg telemetry</h2>
<p>Prometheus metrics at <a href="/metrics">/metrics</a>.</p>
</body></html>
"#;
