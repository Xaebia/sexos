// SPDX-License-Identifier: GPL-3.0-only
//! Security regression tests for `sex-edge` (AMOK19-S3).

use sex_edge::rustdesk::{
    HbbsAction, HbbsRequest, HbbsResponse, HbbsServer, NatType, RustDeskEngine, RustDeskError,
    RustDeskLimits, RUSTDESK_RELAY_PORT,
};
use sex_edge::{ct_eq, hmac_sha256, EdgeEngine};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

#[test]
fn edge_engine_and_rustdesk_never_fallback_to_static_0x5a_key() {
    let mut edge = EdgeEngine::new(
        "https://acme-v02.api.letsencrypt.org/directory",
        "thumb",
        "zima.lan",
        "nonce",
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
        64,
        64,
    );
    assert!(
        !edge.rustdesk.hbbs.has_server_key(),
        "EdgeEngine::new must not install a static RustDesk key"
    );

    let alice_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10)), 40001);
    let bob_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 20)), 40002);

    edge.rustdesk.hbbs.handle_request(
        alice_addr,
        HbbsRequest::RegisterPeer {
            peer_id: "alice".into(),
            uuid: [1u8; 16],
            public_key: [11u8; 32],
            nat_type: NatType::Symmetric,
            software_version: "1.3.0".into(),
        },
        1_000,
    );
    edge.rustdesk.hbbs.handle_request(
        bob_addr,
        HbbsRequest::RegisterPeer {
            peer_id: "bob".into(),
            uuid: [2u8; 16],
            public_key: [22u8; 32],
            nat_type: NatType::Symmetric,
            software_version: "1.3.0".into(),
        },
        1_000,
    );

    // Without an explicitly provisioned key, RequestRelay MUST fail closed (never mint a ticket
    // using a static [0x5a; 32] fallback secret).
    let actions = edge.rustdesk.hbbs.handle_request(
        alice_addr,
        HbbsRequest::RequestRelay {
            requester_id: "alice".into(),
            target_id: "bob".into(),
            access_key: None,
        },
        1_500,
    );
    assert_eq!(
        actions,
        vec![HbbsAction::Reply {
            to: alice_addr,
            response: HbbsResponse::Error(RustDeskError::MissingServerKey),
        }],
        "unkeyed EdgeEngine::new().rustdesk must fail closed with MissingServerKey"
    );

    // Same for RustDeskEngine::narwal_default(..., None) — even if caller supplies [0x5a; 32]!
    let mut rd = RustDeskEngine::narwal_default("rustdesk.zima.lan", None);
    assert!(!rd.hbbs.has_server_key());
    rd.hbbs.handle_request(
        bob_addr,
        HbbsRequest::RegisterPeer {
            peer_id: "bob".into(),
            uuid: [2u8; 16],
            public_key: [22u8; 32],
            nat_type: NatType::Asymmetric,
            software_version: "1.3.0".into(),
        },
        1_000,
    );
    let punch = rd.hbbs.handle_request(
        alice_addr,
        HbbsRequest::PunchHole {
            requester_id: "alice".into(),
            target_id: "bob".into(),
            nat_type: NatType::Asymmetric,
            access_key: Some([0x5au8; 32]),
        },
        1_500,
    );
    assert_eq!(
        punch,
        vec![HbbsAction::Reply {
            to: alice_addr,
            response: HbbsResponse::Error(RustDeskError::MissingServerKey),
        }]
    );
}

#[test]
fn rustdesk_and_edge_engine_reject_all_zero_keys_and_use_explicit_key() {
    assert_eq!(
        RustDeskEngine::new_with_key("rustdesk.zima.lan", [0u8; 32]).unwrap_err(),
        RustDeskError::InvalidServerKey
    );
    assert_eq!(
        HbbsServer::new_with_key(
            "rustdesk.zima.lan",
            RUSTDESK_RELAY_PORT,
            RustDeskLimits::narwal_preset(),
            [0u8; 32]
        )
        .unwrap_err(),
        RustDeskError::InvalidServerKey
    );
    assert_eq!(
        EdgeEngine::new_with_keys(
            "https://acme-v02.api.letsencrypt.org/directory",
            "thumb",
            "zima.lan",
            "nonce",
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            64,
            64,
            [0u8; 32],
            [0x11u8; 32],
        )
        .err(),
        Some(RustDeskError::InvalidServerKey)
    );
    assert_eq!(
        EdgeEngine::new_with_keys(
            "https://acme-v02.api.letsencrypt.org/directory",
            "thumb",
            "zima.lan",
            "nonce",
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            64,
            64,
            [0x22u8; 32],
            [0u8; 32],
        )
        .err(),
        Some(RustDeskError::InvalidServerKey)
    );

    // Explicitly keyed EdgeEngine mints tickets with the provisioned key, NOT [0x5a; 32].
    let explicit_key = [0x99u8; 32];
    let mut edge = EdgeEngine::new_with_keys(
        "https://acme-v02.api.letsencrypt.org/directory",
        "thumb",
        "zima.lan",
        "nonce",
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
        64,
        64,
        [0x33u8; 32],
        explicit_key,
    )
    .expect("non-zero keys must succeed");
    assert!(edge.rustdesk.hbbs.has_server_key());

    let alice_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10)), 40001);
    let bob_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 20)), 40002);
    edge.rustdesk.hbbs.handle_request(
        bob_addr,
        HbbsRequest::RegisterPeer {
            peer_id: "bob".into(),
            uuid: [2u8; 16],
            public_key: [22u8; 32],
            nat_type: NatType::Symmetric,
            software_version: "1.3.0".into(),
        },
        1_000,
    );

    // Static [0x5a; 32] or missing access_key must be rejected as UnauthorizedKey.
    for bad in [None, Some([0x5au8; 32])] {
        let res = edge.rustdesk.hbbs.handle_request(
            alice_addr,
            HbbsRequest::RequestRelay {
                requester_id: "alice".into(),
                target_id: "bob".into(),
                access_key: bad,
            },
            1_500,
        );
        assert_eq!(
            res,
            vec![HbbsAction::Reply {
                to: alice_addr,
                response: HbbsResponse::Error(RustDeskError::UnauthorizedKey),
            }]
        );
    }

    // Valid explicit key succeeds and produces ticket derived from explicit_key (never [0x5a; 32]).
    let ok = edge.rustdesk.hbbs.handle_request(
        alice_addr,
        HbbsRequest::RequestRelay {
            requester_id: "alice".into(),
            target_id: "bob".into(),
            access_key: Some(explicit_key),
        },
        1_500,
    );
    let relay_id = match &ok[0] {
        HbbsAction::Reply {
            response: HbbsResponse::RelayAssigned(ticket),
            ..
        } => ticket.relay_id.clone(),
        other => panic!("expected RelayAssigned, got {other:?}"),
    };
    let legacy_mac = hmac_sha256(&[0x5au8; 32], b"alice|bob|1500|1");
    let legacy_id: String = legacy_mac[..12].iter().map(|b| format!("{b:02x}")).collect();
    assert_ne!(
        relay_id, legacy_id,
        "relay ticket must not use static [0x5a; 32]"
    );

    // Constant-time compare re-export works properly.
    assert!(ct_eq(b"secret-token-value", b"secret-token-value"));
    assert!(!ct_eq(b"secret-token-value", b"secret-token-valuf"));
    assert!(!ct_eq(b"short", b"longer"));
}
