// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Who may run the store-wide operator commands (global STATS and SHARDS,
//! RECLAIM): decided from facts the server resolved itself - the backend's
//! verified identity, or the address of the socket it accepted - never from
//! anything a frame says. Pure: the policy, the peer's facts and the
//! predicate, apart from the listeners that apply them.

use std::net::IpAddr;

/// Whether a server without a tenant backend has an operator at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdminChannel {
    /// No operator without a backend: the operator commands are refused,
    /// on loopback too.
    #[default]
    None,
    /// Without a backend, a peer on a loopback address is the operator.
    /// Every local process that can reach the port is that peer: this names
    /// no user, UID or container.
    Loopback,
}

impl std::str::FromStr for AdminChannel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "loopback" => Ok(Self::Loopback),
            other => Err(format!(
                "unknown admin channel {other:?} (expected none or loopback)"
            )),
        }
    }
}

/// What the accepted socket's address says: `(known, loopback)`. An
/// IPv4-mapped IPv6 address is its IPv4 address; no address is unknown.
#[must_use]
pub fn peer_facts(peer: Option<IpAddr>) -> (bool, bool) {
    match peer.map(|ip| ip.to_canonical()) {
        Some(ip) => (true, ip.is_loopback()),
        None => (false, false),
    }
}

/// Whether the caller is the operator. With a backend, only its verified
/// admin is, whatever the channel; without one, only a known loopback peer
/// of a server that opted into the loopback channel.
#[must_use]
pub const fn operator_granted(
    backend_present: bool,
    authenticated: bool,
    backend_admin: bool,
    local_enabled: bool,
    peer_known: bool,
    peer_loopback: bool,
) -> bool {
    if backend_present {
        authenticated && backend_admin
    } else {
        local_enabled && peer_known && peer_loopback
    }
}

/// [`operator_granted`] for a caller of a server without a backend.
#[must_use]
pub fn local_operator(channel: AdminChannel, peer: Option<IpAddr>) -> bool {
    let (known, loopback) = peer_facts(peer);
    operator_granted(
        false,
        false,
        false,
        channel == AdminChannel::Loopback,
        known,
        loopback,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_peer_s_facts_come_from_its_address() {
        for (peer, facts) in [
            (Some("127.0.0.1"), (true, true)),
            (Some("127.0.0.2"), (true, true)),
            (Some("::1"), (true, true)),
            (Some("::ffff:127.0.0.1"), (true, true)),
            (Some("192.0.2.1"), (true, false)),
            (Some("::ffff:192.0.2.1"), (true, false)),
            (Some("2001:db8::1"), (true, false)),
            (None, (false, false)),
        ] {
            assert_eq!(
                peer_facts(peer.map(|p| p.parse().unwrap())),
                facts,
                "{peer:?}"
            );
        }
    }

    /// Every row of the predicate, the incoherent ones a faulty caller could
    /// produce included.
    #[test]
    fn every_row_of_the_predicate() {
        for row in 0u8..64 {
            let bit = |i: u8| row & (1 << i) != 0;
            let (backend, authenticated, admin, enabled, known, local) =
                (bit(0), bit(1), bit(2), bit(3), bit(4), bit(5));
            let expected = if backend {
                authenticated && admin
            } else {
                enabled && known && local
            };
            assert_eq!(
                operator_granted(backend, authenticated, admin, enabled, known, local),
                expected,
                "row {row:06b}"
            );
        }
    }

    #[test]
    fn the_channel_parses_only_its_two_names() {
        assert_eq!("none".parse(), Ok(AdminChannel::None));
        assert_eq!("loopback".parse(), Ok(AdminChannel::Loopback));
        for bad in ["", "Loopback", "local", "loopback ", "all"] {
            assert!(bad.parse::<AdminChannel>().is_err(), "{bad:?}");
        }
        assert_eq!(AdminChannel::default(), AdminChannel::None);
        let local = Some("127.0.0.1".parse().unwrap());
        assert!(
            !local_operator(AdminChannel::None, local),
            "no implicit local operator"
        );
        assert!(local_operator(AdminChannel::Loopback, local));
        assert!(!local_operator(
            AdminChannel::Loopback,
            Some("192.0.2.1".parse().unwrap())
        ));
        assert!(!local_operator(AdminChannel::Loopback, None));
    }
}
