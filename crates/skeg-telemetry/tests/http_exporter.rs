// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The exporter binds where it is told, says where it bound, and fails
//! where it is called.
//!
//! Before this test `spawn` bound inside the thread it started: the caller
//! got a `JoinHandle` before any bind happened, so an occupied port was an
//! `Err` inside a handle nobody joined, the server's log announced an
//! exporter that did not exist, and port 0 could not be announced at all
//! because nobody knew what it became.
#![cfg(feature = "http")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

fn get(addr: std::net::SocketAddr, path: &str) -> String {
    let mut s = TcpStream::connect(addr).expect("connect");
    write!(s, "GET {path} HTTP/1.0\r\nHost: localhost\r\n\r\n").expect("send");
    let mut body = String::new();
    s.read_to_string(&mut body).expect("read");
    body
}

#[test]
fn spawn_on_port_zero_returns_the_port_it_bound() {
    let (addr, _handle) =
        skeg_telemetry::http::spawn("127.0.0.1:0".parse().unwrap()).expect("bind");
    assert_ne!(
        addr.port(),
        0,
        "the ephemeral port must be resolved and returned"
    );
    let body = get(addr, "/metrics");
    assert!(
        body.starts_with("HTTP/1."),
        "the returned address answers: {body:?}"
    );
}

#[test]
fn spawn_on_an_occupied_port_fails_in_the_caller() {
    let holder = TcpListener::bind("127.0.0.1:0").expect("hold a port");
    let taken = holder.local_addr().unwrap();
    let result = skeg_telemetry::http::spawn(taken);
    assert!(
        result.is_err(),
        "an occupied port must be an Err where spawn is called, not inside a thread nobody joins"
    );
}
