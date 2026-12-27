// SPDX-License-Identifier: GPL-3.0-only
//! RustDesk Rendezvous / ID Server (`hbbs`) and Relay Bridge (`hbbr`) — ports 21115–21119.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) implementation matching `narwal`'s
//! preset resource caps:
//! - `hbbs` (ports 21115 NAT-test, 21116 ID/heartbeat/hole-punch, 21118 WS ID):
//!   peer registration, public-key binding, heartbeat liveness, NAT-type tracking,
//!   direct UDP/TCP punch-hole peer lookup, and relay rendezvous handoff.
//! - `hbbr` (ports 21117 TCP relay, 21119 WS relay):
//!   session pairing by `relay_id`, bounded pending-peer buffering, bidirectional
//!   byte-forwarding state machine, per-session bandwidth/frame caps, and idle GC.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::net::SocketAddr;
use sex_http::tls13_trust_hsts::{ct_eq, hmac_sha256};

/// Standard RustDesk TCP NAT type test port (`hbbs`).
pub const RUSTDESK_NAT_TEST_PORT: u16 = 21115;
/// Standard RustDesk TCP/UDP ID registration, heartbeat & hole-punch port (`hbbs`).
pub const RUSTDESK_ID_PORT: u16 = 21116;
/// Standard RustDesk TCP relay port (`hbbr`).
pub const RUSTDESK_RELAY_PORT: u16 = 21117;
/// Standard RustDesk WebSocket ID port (`hbbs`).
pub const RUSTDESK_WS_ID_PORT: u16 = 21118;
/// Standard RustDesk WebSocket relay port (`hbbr`).
pub const RUSTDESK_WS_RELAY_PORT: u16 = 21119;

/// Resource limits matching `narwal`'s preset server caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RustDeskLimits {
    /// Maximum simultaneously registered peers in `hbbs`.
    pub max_registered_peers: usize,
    /// Maximum simultaneous relay sessions in `hbbr`.
    pub max_relay_sessions: usize,
    /// Maximum single relay frame payload size in bytes.
    pub max_frame_bytes: usize,
    /// Maximum buffered bytes while waiting for the second peer to join a relay session.
    pub max_pending_buffer_bytes: usize,
    /// Peer heartbeat expiry duration in milliseconds.
    pub peer_ttl_ms: u64,
    /// Relay session idle timeout in milliseconds.
    pub relay_idle_timeout_ms: u64,
    /// Optional per-session cumulative byte quota (`0` = unlimited).
    pub max_session_bytes: u64,
}

impl RustDeskLimits {
    /// Default `narwal` production caps.
    pub const fn narwal_preset() -> Self {
        Self {
            max_registered_peers: 1024,
            max_relay_sessions: 256,
            max_frame_bytes: 64 * 1024,
            max_pending_buffer_bytes: 32 * 1024,
            peer_ttl_ms: 60_000,
            relay_idle_timeout_ms: 120_000,
            max_session_bytes: 0,
        }
    }
}

impl Default for RustDeskLimits {
    fn default() -> Self {
        Self::narwal_preset()
    }
}

/// Errors produced by `hbbs` and `hbbr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RustDeskError {
    EmptyPeerId,
    InvalidPublicKey,
    PeerCapacityReached,
    RelayCapacityReached,
    PeerNotFound,
    PeerOffline,
    UnauthorizedKey,
    MissingServerKey,
    InvalidServerKey,
    SessionNotFound,
    SessionAlreadyPaired,
    SessionNotPaired,
    FrameTooLarge,
    BufferOverflow,
    BandwidthQuotaExceeded,
    MalformedWireFrame,
}

/// Observed NAT classification reported by a RustDesk client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NatType {
    Unknown = 0,
    Asymmetric = 1,
    Symmetric = 2,
}

impl NatType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Asymmetric,
            2 => Self::Symmetric,
            _ => Self::Unknown,
        }
    }
}

/// A registered RustDesk peer tracked by `hbbs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredPeer {
    pub peer_id: String,
    pub uuid: [u8; 16],
    pub public_key: [u8; 32],
    pub addr: SocketAddr,
    pub nat_type: NatType,
    pub software_version: String,
    pub last_seen_ms: u64,
}

/// Incoming `hbbs` rendezvous messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HbbsRequest {
    /// Initial peer registration / keepalive heartbeat (`21116` UDP/TCP).
    RegisterPeer {
        peer_id: String,
        uuid: [u8; 16],
        public_key: [u8; 32],
        nat_type: NatType,
        software_version: String,
    },
    /// Lightweight heartbeat refreshing address and TTL.
    Heartbeat {
        peer_id: String,
        nat_type: NatType,
    },
    /// Request hole-punching peer lookup for `target_id`.
    PunchHole {
        requester_id: String,
        target_id: String,
        nat_type: NatType,
        /// Optional server access key when key-only mode is enabled.
        access_key: Option<[u8; 32]>,
    },
    /// Explicit fallback request to allocate an `hbbr` relay rendezvous.
    RequestRelay {
        requester_id: String,
        target_id: String,
        access_key: Option<[u8; 32]>,
    },
    /// NAT type probe on port `21115`.
    TestNat { peer_id: String },
}

/// Outgoing `hbbs` rendezvous actions emitted for the transport layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HbbsAction {
    /// Reply directly to the requesting peer's socket.
    Reply {
        to: SocketAddr,
        response: HbbsResponse,
    },
    /// Push a punch-hole or relay-join notification to the target peer.
    NotifyTarget {
        to: SocketAddr,
        notification: HbbsNotification,
    },
}

/// Direct `hbbs` responses sent back to the requester.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HbbsResponse {
    RegisterAck {
        accepted: bool,
        request_pk: bool,
    },
    HeartbeatAck {
        ok: bool,
        ttl_ms: u64,
    },
    PunchHolePeer {
        target_id: String,
        target_addr: SocketAddr,
        target_pk: [u8; 32],
        /// Set when direct hole-punching is unlikely (symmetric NAT) and relay is recommended.
        relay_fallback: Option<RelayTicket>,
    },
    RelayAssigned(RelayTicket),
    NatObserved {
        observed_addr: SocketAddr,
        nat_type: NatType,
    },
    Error(RustDeskError),
}

/// Out-of-band notification sent by `hbbs` to a target peer so both sides punch or join relay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HbbsNotification {
    PunchHoleIncoming {
        requester_id: String,
        requester_addr: SocketAddr,
        requester_pk: [u8; 32],
    },
    JoinRelay {
        requester_id: String,
        ticket: RelayTicket,
    },
}

/// Relay rendezvous ticket issued by `hbbs` and redeemed against `hbbr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelayTicket {
    pub relay_id: String,
    pub relay_server: String,
    pub relay_port: u16,
    pub target_pk: [u8; 32],
}

/// RustDesk `hbbs` Rendezvous / ID Server engine.
#[derive(Clone, Debug)]
pub struct HbbsServer {
    pub limits: RustDeskLimits,
    pub relay_host: String,
    pub relay_port: u16,
    /// Required 32-byte server key (`-k` key-only mode). When `None` or all-zero,
    /// `PunchHole` and `RequestRelay` fail closed (`MissingServerKey` / `InvalidServerKey`)
    /// rather than falling back to any static secret.
    pub server_key: Option<[u8; 32]>,
    peers: BTreeMap<String, RegisteredPeer>,
    next_relay_seq: u64,
}

impl HbbsServer {
    /// Creates an `HbbsServer` with an explicit non-zero 32-byte server key.
    ///
    /// Rejects all-zero keys with [`RustDeskError::InvalidServerKey`].
    pub fn new_with_key(
        relay_host: impl Into<String>,
        relay_port: u16,
        limits: RustDeskLimits,
        server_key: [u8; 32],
    ) -> Result<Self, RustDeskError> {
        if server_key == [0u8; 32] {
            return Err(RustDeskError::InvalidServerKey);
        }
        Ok(Self {
            limits,
            relay_host: relay_host.into(),
            relay_port,
            server_key: Some(server_key),
            peers: BTreeMap::new(),
            next_relay_seq: 1,
        })
    }

    /// Creates an `HbbsServer`. If `server_key` is `None` or all-zero, no static fallback
    /// key is installed and `PunchHole` / `RequestRelay` fail closed until a valid key is
    /// configured via [`Self::set_server_key`].
    pub fn new(
        relay_host: impl Into<String>,
        relay_port: u16,
        limits: RustDeskLimits,
        server_key: Option<[u8; 32]>,
    ) -> Self {
        let valid_key = server_key.filter(|k| *k != [0u8; 32]);
        Self {
            limits,
            relay_host: relay_host.into(),
            relay_port,
            server_key: valid_key,
            peers: BTreeMap::new(),
            next_relay_seq: 1,
        }
    }

    /// Returns `true` when a valid non-zero server/ticket key is configured.
    pub fn has_server_key(&self) -> bool {
        self.active_key().is_ok()
    }

    /// Configures or rotates the 32-byte server/ticket key, rejecting all-zero keys.
    pub fn set_server_key(&mut self, server_key: [u8; 32]) -> Result<(), RustDeskError> {
        if server_key == [0u8; 32] {
            return Err(RustDeskError::InvalidServerKey);
        }
        self.server_key = Some(server_key);
        Ok(())
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn peer(&self, peer_id: &str) -> Option<&RegisteredPeer> {
        self.peers.get(peer_id)
    }

    /// Processes an incoming `hbbs` request from `from_addr` at `now_ms`.
    pub fn handle_request(
        &mut self,
        from_addr: SocketAddr,
        req: HbbsRequest,
        now_ms: u64,
    ) -> Vec<HbbsAction> {
        match req {
            HbbsRequest::RegisterPeer {
                peer_id,
                uuid,
                public_key,
                nat_type,
                software_version,
            } => {
                if peer_id.trim().is_empty() {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::EmptyPeerId),
                    }];
                }
                if public_key == [0u8; 32] {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::InvalidPublicKey),
                    }];
                }
                if !self.peers.contains_key(&peer_id)
                    && self.peers.len() >= self.limits.max_registered_peers
                {
                    self.sweep_expired(now_ms);
                    if self.peers.len() >= self.limits.max_registered_peers {
                        return vec![HbbsAction::Reply {
                            to: from_addr,
                            response: HbbsResponse::Error(RustDeskError::PeerCapacityReached),
                        }];
                    }
                }
                self.peers.insert(
                    peer_id.clone(),
                    RegisteredPeer {
                        peer_id,
                        uuid,
                        public_key,
                        addr: from_addr,
                        nat_type,
                        software_version,
                        last_seen_ms: now_ms,
                    },
                );
                vec![HbbsAction::Reply {
                    to: from_addr,
                    response: HbbsResponse::RegisterAck {
                        accepted: true,
                        request_pk: false,
                    },
                }]
            }
            HbbsRequest::Heartbeat { peer_id, nat_type } => {
                if let Some(peer) = self.peers.get_mut(&peer_id) {
                    peer.addr = from_addr;
                    peer.nat_type = nat_type;
                    peer.last_seen_ms = now_ms;
                    vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::HeartbeatAck {
                            ok: true,
                            ttl_ms: self.limits.peer_ttl_ms,
                        },
                    }]
                } else {
                    vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::RegisterAck {
                            accepted: false,
                            request_pk: true,
                        },
                    }]
                }
            }
            HbbsRequest::PunchHole {
                requester_id,
                target_id,
                nat_type,
                access_key,
            } => {
                if let Err(err) = self.check_key(access_key) {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(err),
                    }];
                }
                let Some(target) = self.peers.get(&target_id).cloned() else {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::PeerNotFound),
                    }];
                };
                if now_ms.saturating_sub(target.last_seen_ms) > self.limits.peer_ttl_ms {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::PeerOffline),
                    }];
                }
                let req_pk = self
                    .peers
                    .get(&requester_id)
                    .map(|p| p.public_key)
                    .unwrap_or([0u8; 32]);

                let needs_relay =
                    nat_type == NatType::Symmetric || target.nat_type == NatType::Symmetric;
                let relay_fallback = if needs_relay {
                    match self.mint_relay_ticket(&requester_id, &target_id, target.public_key, now_ms)
                    {
                        Ok(ticket) => Some(ticket),
                        Err(err) => {
                            return vec![HbbsAction::Reply {
                                to: from_addr,
                                response: HbbsResponse::Error(err),
                            }];
                        }
                    }
                } else {
                    None
                };

                let mut actions = Vec::with_capacity(2);
                actions.push(HbbsAction::Reply {
                    to: from_addr,
                    response: HbbsResponse::PunchHolePeer {
                        target_id: target.peer_id.clone(),
                        target_addr: target.addr,
                        target_pk: target.public_key,
                        relay_fallback: relay_fallback.clone(),
                    },
                });
                if let Some(ticket) = relay_fallback {
                    actions.push(HbbsAction::NotifyTarget {
                        to: target.addr,
                        notification: HbbsNotification::JoinRelay {
                            requester_id,
                            ticket,
                        },
                    });
                } else {
                    actions.push(HbbsAction::NotifyTarget {
                        to: target.addr,
                        notification: HbbsNotification::PunchHoleIncoming {
                            requester_id,
                            requester_addr: from_addr,
                            requester_pk: req_pk,
                        },
                    });
                }
                actions
            }
            HbbsRequest::RequestRelay {
                requester_id,
                target_id,
                access_key,
            } => {
                if let Err(err) = self.check_key(access_key) {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(err),
                    }];
                }
                let Some(target) = self.peers.get(&target_id).cloned() else {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::PeerNotFound),
                    }];
                };
                if now_ms.saturating_sub(target.last_seen_ms) > self.limits.peer_ttl_ms {
                    return vec![HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::Error(RustDeskError::PeerOffline),
                    }];
                }
                let ticket =
                    match self.mint_relay_ticket(&requester_id, &target_id, target.public_key, now_ms)
                    {
                        Ok(t) => t,
                        Err(err) => {
                            return vec![HbbsAction::Reply {
                                to: from_addr,
                                response: HbbsResponse::Error(err),
                            }];
                        }
                    };
                vec![
                    HbbsAction::Reply {
                        to: from_addr,
                        response: HbbsResponse::RelayAssigned(ticket.clone()),
                    },
                    HbbsAction::NotifyTarget {
                        to: target.addr,
                        notification: HbbsNotification::JoinRelay {
                            requester_id,
                            ticket,
                        },
                    },
                ]
            }
            HbbsRequest::TestNat { peer_id } => {
                let nat_type = self
                    .peers
                    .get(&peer_id)
                    .map(|p| {
                        if p.addr.port() == from_addr.port() {
                            NatType::Asymmetric
                        } else {
                            NatType::Symmetric
                        }
                    })
                    .unwrap_or(NatType::Unknown);
                vec![HbbsAction::Reply {
                    to: from_addr,
                    response: HbbsResponse::NatObserved {
                        observed_addr: from_addr,
                        nat_type,
                    },
                }]
            }
        }
    }

    /// Evicts peers whose `last_seen_ms` exceeds `limits.peer_ttl_ms`.
    pub fn sweep_expired(&mut self, now_ms: u64) -> usize {
        let ttl = self.limits.peer_ttl_ms;
        let before = self.peers.len();
        self.peers
            .retain(|_, p| now_ms.saturating_sub(p.last_seen_ms) <= ttl);
        before.saturating_sub(self.peers.len())
    }

    fn active_key(&self) -> Result<[u8; 32], RustDeskError> {
        let key = self.server_key.ok_or(RustDeskError::MissingServerKey)?;
        if key == [0u8; 32] {
            return Err(RustDeskError::InvalidServerKey);
        }
        Ok(key)
    }

    fn check_key(&self, provided: Option<[u8; 32]>) -> Result<(), RustDeskError> {
        let expected = self.active_key()?;
        if provided.is_some_and(|k| ct_eq(&k, &expected)) {
            Ok(())
        } else {
            Err(RustDeskError::UnauthorizedKey)
        }
    }

    fn mint_relay_ticket(
        &mut self,
        requester_id: &str,
        target_id: &str,
        target_pk: [u8; 32],
        now_ms: u64,
    ) -> Result<RelayTicket, RustDeskError> {
        let secret = self.active_key()?;
        let seq = self.next_relay_seq;
        self.next_relay_seq = self.next_relay_seq.saturating_add(1);
        let seed = format!("{requester_id}|{target_id}|{now_ms}|{seq}");
        let mac = hmac_sha256(&secret, seed.as_bytes());
        let mut relay_id = String::with_capacity(24);
        for b in &mac[..12] {
            relay_id.push_str(&format!("{b:02x}"));
        }
        Ok(RelayTicket {
            relay_id,
            relay_server: self.relay_host.clone(),
            relay_port: self.relay_port,
            target_pk,
        })
    }
}

// ============================================================================
// hbbr — Relay Bridge Session Pairing & Byte-Forwarding State Machine
// ============================================================================

/// Pairing state of an `hbbr` relay session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelaySessionState {
    WaitingForPeer,
    Paired,
}

/// Active `hbbr` relay session pairing two TCP/WS connection IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelaySession {
    pub relay_id: String,
    pub initiator_conn: u64,
    pub responder_conn: Option<u64>,
    pub state: RelaySessionState,
    pub created_ms: u64,
    pub last_activity_ms: u64,
    pub bytes_initiator_to_responder: u64,
    pub bytes_responder_to_initiator: u64,
    pending_from_initiator: Vec<u8>,
}

impl RelaySession {
    pub fn total_bytes(&self) -> u64 {
        self.bytes_initiator_to_responder
            .saturating_add(self.bytes_responder_to_initiator)
    }
}

/// Output action produced by [`HbbrRelay`] for the socket layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelayAction {
    /// Forward `payload` bytes to `to_conn`.
    Forward { to_conn: u64, payload: Vec<u8> },
    /// Payload was buffered while waiting for the peer to join the session.
    Buffered,
    /// Close the peer connection (e.g. due to partner disconnect or idle timeout).
    CloseConn(u64),
}

/// Pure `#![no_std]` RustDesk `hbbr` Relay Bridge state machine.
#[derive(Clone, Debug)]
pub struct HbbrRelay {
    pub limits: RustDeskLimits,
    sessions: BTreeMap<String, RelaySession>,
    conn_to_session: BTreeMap<u64, String>,
    total_bytes_relayed: u64,
}

impl HbbrRelay {
    pub fn new(limits: RustDeskLimits) -> Self {
        Self {
            limits,
            sessions: BTreeMap::new(),
            conn_to_session: BTreeMap::new(),
            total_bytes_relayed: 0,
        }
    }

    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn session(&self, relay_id: &str) -> Option<&RelaySession> {
        self.sessions.get(relay_id)
    }

    pub fn total_bytes_relayed(&self) -> u64 {
        self.total_bytes_relayed
    }

    /// Opens or joins a relay session identified by `relay_id`.
    pub fn attach_connection(
        &mut self,
        relay_id: &str,
        conn_id: u64,
        now_ms: u64,
    ) -> Result<Vec<RelayAction>, RustDeskError> {
        if let Some(session) = self.sessions.get_mut(relay_id) {
            if session.state == RelaySessionState::Paired || session.initiator_conn == conn_id {
                return Err(RustDeskError::SessionAlreadyPaired);
            }
            session.responder_conn = Some(conn_id);
            session.state = RelaySessionState::Paired;
            session.last_activity_ms = now_ms;
            self.conn_to_session.insert(conn_id, relay_id.to_string());

            let mut actions = Vec::new();
            if !session.pending_from_initiator.is_empty() {
                let flushed = core::mem::take(&mut session.pending_from_initiator);
                let len = flushed.len() as u64;
                session.bytes_initiator_to_responder =
                    session.bytes_initiator_to_responder.saturating_add(len);
                self.total_bytes_relayed = self.total_bytes_relayed.saturating_add(len);
                actions.push(RelayAction::Forward {
                    to_conn: conn_id,
                    payload: flushed,
                });
            }
            return Ok(actions);
        }

        if self.sessions.len() >= self.limits.max_relay_sessions {
            return Err(RustDeskError::RelayCapacityReached);
        }

        let session = RelaySession {
            relay_id: relay_id.to_string(),
            initiator_conn: conn_id,
            responder_conn: None,
            state: RelaySessionState::WaitingForPeer,
            created_ms: now_ms,
            last_activity_ms: now_ms,
            bytes_initiator_to_responder: 0,
            bytes_responder_to_initiator: 0,
            pending_from_initiator: Vec::new(),
        };
        self.sessions.insert(relay_id.to_string(), session);
        self.conn_to_session.insert(conn_id, relay_id.to_string());
        Ok(Vec::new())
    }

    /// Forwards `data` received on `from_conn` to its paired partner connection.
    pub fn forward_bytes(
        &mut self,
        from_conn: u64,
        data: &[u8],
        now_ms: u64,
    ) -> Result<RelayAction, RustDeskError> {
        if data.len() > self.limits.max_frame_bytes {
            return Err(RustDeskError::FrameTooLarge);
        }
        let relay_id = self
            .conn_to_session
            .get(&from_conn)
            .ok_or(RustDeskError::SessionNotFound)?
            .clone();
        let session = self
            .sessions
            .get_mut(&relay_id)
            .ok_or(RustDeskError::SessionNotFound)?;

        if self.limits.max_session_bytes > 0
            && session.total_bytes().saturating_add(data.len() as u64)
                > self.limits.max_session_bytes
        {
            return Err(RustDeskError::BandwidthQuotaExceeded);
        }

        session.last_activity_ms = now_ms;

        if session.state == RelaySessionState::WaitingForPeer {
            if session.initiator_conn != from_conn {
                return Err(RustDeskError::SessionNotPaired);
            }
            if session.pending_from_initiator.len() + data.len()
                > self.limits.max_pending_buffer_bytes
            {
                return Err(RustDeskError::BufferOverflow);
            }
            session.pending_from_initiator.extend_from_slice(data);
            return Ok(RelayAction::Buffered);
        }

        let (to_conn, is_initiator) = if from_conn == session.initiator_conn {
            (
                session.responder_conn.ok_or(RustDeskError::SessionNotPaired)?,
                true,
            )
        } else if session.responder_conn == Some(from_conn) {
            (session.initiator_conn, false)
        } else {
            return Err(RustDeskError::SessionNotFound);
        };

        let len = data.len() as u64;
        if is_initiator {
            session.bytes_initiator_to_responder =
                session.bytes_initiator_to_responder.saturating_add(len);
        } else {
            session.bytes_responder_to_initiator =
                session.bytes_responder_to_initiator.saturating_add(len);
        }
        self.total_bytes_relayed = self.total_bytes_relayed.saturating_add(len);

        Ok(RelayAction::Forward {
            to_conn,
            payload: data.to_vec(),
        })
    }

    /// Closes `conn_id`, tears down its relay session, and returns a [`RelayAction::CloseConn`]
    /// for the partner connection if one was paired.
    pub fn close_connection(&mut self, conn_id: u64) -> Option<RelayAction> {
        let relay_id = self.conn_to_session.remove(&conn_id)?;
        let session = self.sessions.remove(&relay_id)?;
        let partner = if session.initiator_conn == conn_id {
            session.responder_conn
        } else {
            Some(session.initiator_conn)
        };
        if let Some(p) = partner {
            self.conn_to_session.remove(&p);
            Some(RelayAction::CloseConn(p))
        } else {
            None
        }
    }

    /// Reclaims idle or orphaned relay sessions and returns `CloseConn` actions for all torn-down sockets.
    pub fn sweep_idle(&mut self, now_ms: u64) -> Vec<RelayAction> {
        let timeout = self.limits.relay_idle_timeout_ms;
        let expired: Vec<String> = self
            .sessions
            .iter()
            .filter(|(_, s)| now_ms.saturating_sub(s.last_activity_ms) >= timeout)
            .map(|(id, _)| id.clone())
            .collect();

        let mut actions = Vec::new();
        for relay_id in expired {
            if let Some(session) = self.sessions.remove(&relay_id) {
                self.conn_to_session.remove(&session.initiator_conn);
                actions.push(RelayAction::CloseConn(session.initiator_conn));
                if let Some(resp) = session.responder_conn {
                    self.conn_to_session.remove(&resp);
                    actions.push(RelayAction::CloseConn(resp));
                }
            }
        }
        actions
    }
}

/// Combined RustDesk `hbbs` + `hbbr` engine embedded in `sex-edge`.
#[derive(Clone, Debug)]
pub struct RustDeskEngine {
    pub hbbs: HbbsServer,
    pub hbbr: HbbrRelay,
}

impl RustDeskEngine {
    /// Creates a `RustDeskEngine` with an explicit non-zero 32-byte server/ticket key
    /// using `narwal`'s preset caps and standard ports (`21115–21119`).
    pub fn new_with_key(
        relay_host: impl Into<String>,
        server_key: [u8; 32],
    ) -> Result<Self, RustDeskError> {
        let limits = RustDeskLimits::narwal_preset();
        Ok(Self {
            hbbs: HbbsServer::new_with_key(relay_host, RUSTDESK_RELAY_PORT, limits, server_key)?,
            hbbr: HbbrRelay::new(limits),
        })
    }

    /// Creates a `RustDeskEngine` using `narwal`'s preset caps and standard ports (`21115–21119`).
    ///
    /// When `server_key` is `None` or all-zero, no static fallback secret is installed and
    /// `hbbs` fails closed on `PunchHole` / `RequestRelay` until configured via
    /// [`HbbsServer::set_server_key`].
    pub fn narwal_default(relay_host: impl Into<String>, server_key: Option<[u8; 32]>) -> Self {
        let limits = RustDeskLimits::narwal_preset();
        Self {
            hbbs: HbbsServer::new(relay_host, RUSTDESK_RELAY_PORT, limits, server_key),
            hbbr: HbbrRelay::new(limits),
        }
    }

    /// Runs periodic maintenance across both `hbbs` peers and `hbbr` relay sessions.
    pub fn tick_gc(&mut self, now_ms: u64) -> (usize, Vec<RelayAction>) {
        let expired_peers = self.hbbs.sweep_expired(now_ms);
        let closed_relays = self.hbbr.sweep_idle(now_ms);
        (expired_peers, closed_relays)
    }
}
