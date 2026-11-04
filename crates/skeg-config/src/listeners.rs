// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Listener requests only: the OS supplies bound endpoints during startup.
use crate::layers::{Layers, ResolveError, Resolved, resolve, resolve_optional};
use std::net::SocketAddr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Resp3,
    Native,
}

/// Pass the engine's current constants here during integration. This core
/// deliberately does not keep a second copy of 6379/7379 or interface defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListenerDefaults {
    pub protocol: Protocol,
    pub resp3: SocketAddr,
    pub native: SocketAddr,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenerLayers {
    pub protocol: Layers<Protocol>,
    pub address: Layers<SocketAddr>,
    pub metrics_port: Layers<u16>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerRequests {
    pub protocol: Resolved<Protocol>,
    pub address: Resolved<SocketAddr>,
    pub metrics_port: Resolved<Option<u16>>,
}

/// Resolve protocol before deriving the default address. An explicit address
/// is never rewritten when another layer changes protocol. No socket or
/// filesystem is opened; network exposure and runtime command allowlists are
/// validated separately before these requests are installed.
pub fn resolve_listeners(
    defaults: ListenerDefaults,
    layers: ListenerLayers,
) -> Result<ListenerRequests, ResolveError> {
    let protocol = resolve(defaults.protocol, layers.protocol, true)?;
    let address_default = match protocol.effective.value {
        Protocol::Resp3 => defaults.resp3,
        Protocol::Native => defaults.native,
    };
    let address = resolve(address_default, layers.address, false)?;
    let metrics_port = resolve_optional(layers.metrics_port, true)?;
    Ok(ListenerRequests {
        protocol,
        address,
        metrics_port,
    })
}
