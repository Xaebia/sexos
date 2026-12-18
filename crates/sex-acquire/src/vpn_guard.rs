// SPDX-License-Identifier: GPL-3.0-only
//! Strict VPN kill-switch and egress policy guard for `sex-acquire`.
//!
//! Mirrors the semantics of `servers/sexnet/src/vpn_policy.rs` (`KillSwitch::Strict`
//! + DNS leak guard) and integrates directly with `sex_torrent::anonymous::AnonymousPolicy`.
//!
//! Every outbound tracker announce, DHT/PEX packet, peer connection, Torznab/RSS
//! indexer HTTP query, and subtitle provider query MUST pass [`VpnGuard::authorize`]
//! before any socket or `sex-io-ring` submission is issued.

use alloc::string::String;
use sex_torrent::anonymous::{self, AnonymousPolicy};
use sex_torrent::{Ip, Millis};

/// Standard cleartext DNS port (UDP/TCP).
pub const DNS_PORT_STANDARD: u16 = 53;
/// DNS-over-TLS (DoT) port.
pub const DNS_PORT_DOT: u16 = 853;

/// Kill-switch enforcement mode (mirrors `sexnet::vpn_policy::KillSwitch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillSwitch {
    /// Fail-open: allow direct egress if the tunnel drops (not recommended for acquisition).
    Off,
    /// Fail-closed: block ALL non-tunnel traffic when the tunnel is down, stale, or
    /// when a caller attempts direct egress outside the bound VPN interface.
    Strict,
}

/// Operational state of the bound VPN tunnel interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelState {
    Down,
    Connecting,
    Up,
    Reconnecting,
}

/// Classification of an outbound network operation from `sex-acquire`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EgressKind {
    TrackerAnnounce,
    DhtPacket,
    PexMessage,
    PeerConnect,
    IndexerQuery,
    SubtitleQuery,
    MetadataApi,
    /// Loopback/local-only administrative traffic (e.g., local `sex-media-srv` webhook).
    LocalLoopback,
}

impl EgressKind {
    /// Whether this traffic class is strictly privacy-sensitive and must never
    /// leave the VPN tunnel under `KillSwitch::Strict` (even to LAN).
    pub const fn requires_tunnel(self) -> bool {
        !matches!(self, EgressKind::LocalLoopback)
    }
}

/// Why an egress attempt was blocked by [`VpnGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EgressBlockedReason {
    /// `KillSwitch::Strict` is active and the VPN tunnel is not `TunnelState::Up`.
    TunnelDown,
    /// `KillSwitch::Strict` is active and the tunnel heartbeat has timed out.
    TunnelStale,
    /// Caller attempted to send privacy-sensitive traffic outside the VPN tunnel.
    NonTunnelEgress,
    /// Non-tunnel DNS egress on port 53 or 853 was blocked by the DNS leak guard.
    DnsLeakBlocked,
    /// `sex_torrent::anonymous::AnonymousPolicy` forbids this protocol (e.g., DHT/PEX).
    AnonymousPolicyDenied,
    /// Outgoing payload failed `sex_torrent::anonymous::audit` (leaked client tag/name).
    PayloadLeakDetected,
}

/// Proof token returned when [`VpnGuard::authorize`] approves an egress operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EgressPermit {
    pub kind: EgressKind,
    pub interface: String,
    pub region: String,
    pub via_tunnel: bool,
    pub issued_at_ms: Millis,
}

/// Audit counters exposed to `sex-ops` Dashboard Workspace and telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VpnAuditStats {
    pub allowed_total: u64,
    pub blocked_total: u64,
    pub blocked_tunnel_down: u64,
    pub blocked_tunnel_stale: u64,
    pub blocked_non_tunnel: u64,
    pub blocked_dns_leak: u64,
    pub blocked_anonymous_policy: u64,
    pub blocked_payload_leak: u64,
    pub region_switches: u64,
    pub last_blocked_at_ms: Option<Millis>,
}

/// Configuration for [`VpnGuard`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VpnGuardConfig {
    pub kill_switch: KillSwitch,
    pub dns_leak_guard: bool,
    pub interface: String,
    pub region: String,
    pub endpoint: Option<(Ip, u16)>,
    /// Maximum age of a tunnel liveness heartbeat before the tunnel is considered stale.
    pub heartbeat_timeout_ms: u64,
    /// Integrated BitTorrent anonymous-mode policy.
    pub anonymous: AnonymousPolicy,
}

impl Default for VpnGuardConfig {
    fn default() -> Self {
        Self {
            kill_switch: KillSwitch::Strict,
            dns_leak_guard: true,
            interface: String::from("wg0"),
            region: String::from("nl-ams-01"),
            endpoint: None,
            heartbeat_timeout_ms: 30_000,
            anonymous: AnonymousPolicy::on(true),
        }
    }
}

/// Returns `true` for IPv4 loopback (`127.0.0.0/8`) or IPv6 loopback (`::1`).
pub const fn is_loopback(ip: Ip) -> bool {
    match ip {
        Ip::V4(b) => b[0] == 127,
        Ip::V6(b) => {
            b[0] == 0
                && b[1] == 0
                && b[2] == 0
                && b[3] == 0
                && b[4] == 0
                && b[5] == 0
                && b[6] == 0
                && b[7] == 0
                && b[8] == 0
                && b[9] == 0
                && b[10] == 0
                && b[11] == 0
                && b[12] == 0
                && b[13] == 0
                && b[14] == 0
                && b[15] == 1
        }
    }
}

/// Enforces `KillSwitch::Strict`, DNS leak prevention, tunnel liveness, and
/// `sex_torrent::anonymous::AnonymousPolicy` across all `sex-acquire` egress paths.
#[derive(Clone, Debug)]
pub struct VpnGuard {
    cfg: VpnGuardConfig,
    state: TunnelState,
    last_heartbeat_ms: Option<Millis>,
    stats: VpnAuditStats,
}

impl VpnGuard {
    /// Creates a new `VpnGuard` starting in `TunnelState::Down` (fail-closed by default).
    pub fn new(cfg: VpnGuardConfig) -> Self {
        Self {
            cfg,
            state: TunnelState::Down,
            last_heartbeat_ms: None,
            stats: VpnAuditStats::default(),
        }
    }

    /// Creates a strict fail-closed guard bound to `interface` and `region`.
    pub fn strict(interface: &str, region: &str) -> Self {
        Self::new(VpnGuardConfig {
            kill_switch: KillSwitch::Strict,
            dns_leak_guard: true,
            interface: String::from(interface),
            region: String::from(region),
            ..VpnGuardConfig::default()
        })
    }

    pub fn config(&self) -> &VpnGuardConfig {
        &self.cfg
    }

    pub fn state(&self) -> TunnelState {
        self.state
    }

    pub fn interface(&self) -> &str {
        &self.cfg.interface
    }

    pub fn region(&self) -> &str {
        &self.cfg.region
    }

    pub fn stats(&self) -> VpnAuditStats {
        self.stats
    }

    pub fn anonymous_policy(&self) -> AnonymousPolicy {
        self.cfg.anonymous
    }

    /// Marks the bound VPN tunnel up and refreshes its liveness heartbeat.
    pub fn mark_tunnel_up(&mut self, now: Millis) {
        self.state = TunnelState::Up;
        self.last_heartbeat_ms = Some(now);
    }

    /// Marks the bound VPN tunnel down (immediately triggers `KillSwitch::Strict`).
    pub fn mark_tunnel_down(&mut self) {
        self.state = TunnelState::Down;
    }

    /// Refreshes tunnel liveness heartbeat while the tunnel is up.
    pub fn heartbeat(&mut self, now: Millis) {
        if self.state == TunnelState::Up {
            self.last_heartbeat_ms = Some(now);
        }
    }

    /// Initiates a region switch (mirrors `vpn-widget` / `sex-edge` region-switch RPC).
    /// Transitions tunnel to `Reconnecting`, blocking egress until `mark_tunnel_up` is called.
    pub fn switch_region(&mut self, new_region: &str, new_endpoint: Option<(Ip, u16)>) {
        self.cfg.region = String::from(new_region);
        self.cfg.endpoint = new_endpoint;
        self.state = TunnelState::Reconnecting;
        self.stats.region_switches = self.stats.region_switches.saturating_add(1);
    }

    /// Returns `true` if the tunnel is `Up` and its heartbeat is within `heartbeat_timeout_ms`.
    pub fn is_tunnel_live(&self, now: Millis) -> bool {
        if self.state != TunnelState::Up {
            return false;
        }
        match self.last_heartbeat_ms {
            Some(hb) => now.saturating_sub(hb) <= self.cfg.heartbeat_timeout_ms,
            None => false,
        }
    }

    fn record_block(&mut self, reason: EgressBlockedReason, now: Millis) -> EgressBlockedReason {
        self.stats.blocked_total = self.stats.blocked_total.saturating_add(1);
        self.stats.last_blocked_at_ms = Some(now);
        match reason {
            EgressBlockedReason::TunnelDown => {
                self.stats.blocked_tunnel_down = self.stats.blocked_tunnel_down.saturating_add(1);
            }
            EgressBlockedReason::TunnelStale => {
                self.stats.blocked_tunnel_stale = self.stats.blocked_tunnel_stale.saturating_add(1);
            }
            EgressBlockedReason::NonTunnelEgress => {
                self.stats.blocked_non_tunnel = self.stats.blocked_non_tunnel.saturating_add(1);
            }
            EgressBlockedReason::DnsLeakBlocked => {
                self.stats.blocked_dns_leak = self.stats.blocked_dns_leak.saturating_add(1);
            }
            EgressBlockedReason::AnonymousPolicyDenied => {
                self.stats.blocked_anonymous_policy =
                    self.stats.blocked_anonymous_policy.saturating_add(1);
            }
            EgressBlockedReason::PayloadLeakDetected => {
                self.stats.blocked_payload_leak = self.stats.blocked_payload_leak.saturating_add(1);
            }
        }
        reason
    }

    /// Authorizes an outbound network operation.
    ///
    /// Checks in order:
    /// 1. DNS leak guard (ports 53/853 outside tunnel).
    /// 2. `sex_torrent::anonymous::AnonymousPolicy` (DHT/PEX/tracker proxy gate).
    /// 3. Loopback exemption (only for `EgressKind::LocalLoopback` to `127.0.0.0/8` / `::1`).
    /// 4. `KillSwitch::Strict` enforcement: requires `via_tunnel == true`,
    ///    `TunnelState::Up`, and fresh heartbeat.
    pub fn authorize(
        &mut self,
        kind: EgressKind,
        dest_ip: Ip,
        dest_port: u16,
        via_tunnel: bool,
        now: Millis,
    ) -> Result<EgressPermit, EgressBlockedReason> {
        // 1. DNS leak guard: never allow cleartext DNS or DoT outside the tunnel.
        if self.cfg.dns_leak_guard
            && !via_tunnel
            && (dest_port == DNS_PORT_STANDARD || dest_port == DNS_PORT_DOT)
            && !is_loopback(dest_ip)
        {
            return Err(self.record_block(EgressBlockedReason::DnsLeakBlocked, now));
        }

        // 2. Local loopback administrative traffic is permitted without the VPN tunnel.
        if kind == EgressKind::LocalLoopback && is_loopback(dest_ip) {
            self.stats.allowed_total = self.stats.allowed_total.saturating_add(1);
            return Ok(EgressPermit {
                kind,
                interface: String::from("lo"),
                region: self.cfg.region.clone(),
                via_tunnel: false,
                issued_at_ms: now,
            });
        }

        // 3. AnonymousPolicy protocol gates (DHT/PEX/tracker).
        match kind {
            EgressKind::DhtPacket if !self.cfg.anonymous.dht_allowed() => {
                return Err(self.record_block(EgressBlockedReason::AnonymousPolicyDenied, now));
            }
            EgressKind::PexMessage if !self.cfg.anonymous.pex_allowed() => {
                return Err(self.record_block(EgressBlockedReason::AnonymousPolicyDenied, now));
            }
            EgressKind::TrackerAnnounce if !self.cfg.anonymous.allow_tracker(via_tunnel) => {
                return Err(self.record_block(EgressBlockedReason::AnonymousPolicyDenied, now));
            }
            _ => {}
        }

        // 4. Strict VPN kill-switch enforcement.
        if self.cfg.kill_switch == KillSwitch::Strict && kind.requires_tunnel() {
            if !via_tunnel {
                return Err(self.record_block(EgressBlockedReason::NonTunnelEgress, now));
            }
            if self.state != TunnelState::Up {
                return Err(self.record_block(EgressBlockedReason::TunnelDown, now));
            }
            if !self.is_tunnel_live(now) {
                return Err(self.record_block(EgressBlockedReason::TunnelStale, now));
            }
        }

        self.stats.allowed_total = self.stats.allowed_total.saturating_add(1);
        Ok(EgressPermit {
            kind,
            interface: self.cfg.interface.clone(),
            region: self.cfg.region.clone(),
            via_tunnel,
            issued_at_ms: now,
        })
    }

    /// Convenience helper for HTTP indexer/subtitle/metadata queries routed via the tunnel.
    pub fn authorize_indexer_query(
        &mut self,
        dest_ip: Ip,
        dest_port: u16,
        via_tunnel: bool,
        now: Millis,
    ) -> Result<EgressPermit, EgressBlockedReason> {
        self.authorize(EgressKind::IndexerQuery, dest_ip, dest_port, via_tunnel, now)
    }

    /// Convenience helper for BitTorrent tracker announces.
    pub fn authorize_tracker_announce(
        &mut self,
        dest_ip: Ip,
        dest_port: u16,
        via_tunnel: bool,
        now: Millis,
    ) -> Result<EgressPermit, EgressBlockedReason> {
        self.authorize(
            EgressKind::TrackerAnnounce,
            dest_ip,
            dest_port,
            via_tunnel,
            now,
        )
    }

    /// Audits an outgoing wire payload using `sex_torrent::anonymous::audit` when
    /// anonymous mode is enabled.
    pub fn audit_outbound(&mut self, payload: &[u8], now: Millis) -> Result<(), EgressBlockedReason> {
        if self.cfg.anonymous.enabled && !anonymous::audit(payload) {
            return Err(self.record_block(EgressBlockedReason::PayloadLeakDetected, now));
        }
        Ok(())
    }

    /// qBittorrent-compatible `connection_status` string reflecting tunnel liveness.
    pub fn qb_connection_status(&self, now: Millis) -> &'static str {
        if self.is_tunnel_live(now) {
            if self.cfg.anonymous.accept_incoming() {
                "connected"
            } else {
                "firewalled"
            }
        } else {
            "disconnected"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PUBLIC_IP: Ip = Ip::V4([198, 51, 100, 42]);
    const LOOPBACK_IP: Ip = Ip::V4([127, 0, 0, 1]);

    #[test]
    fn strict_killswitch_blocks_when_tunnel_down_or_stale() {
        let mut guard = VpnGuard::strict("wg0", "nl-ams-01");
        assert_eq!(guard.state(), TunnelState::Down);

        // Down tunnel blocks indexer & tracker queries.
        assert_eq!(
            guard.authorize_indexer_query(PUBLIC_IP, 443, true, 1_000),
            Err(EgressBlockedReason::TunnelDown)
        );
        assert_eq!(
            guard.authorize_tracker_announce(PUBLIC_IP, 6969, true, 1_000),
            Err(EgressBlockedReason::TunnelDown)
        );
        assert_eq!(guard.stats().blocked_tunnel_down, 2);

        // Bring tunnel up -> allowed.
        guard.mark_tunnel_up(2_000);
        let permit = guard
            .authorize_indexer_query(PUBLIC_IP, 443, true, 5_000)
            .expect("tunnel is live");
        assert_eq!(permit.interface, "wg0");
        assert_eq!(permit.region, "nl-ams-01");

        // Non-tunnel egress still blocked under strict kill-switch.
        assert_eq!(
            guard.authorize_indexer_query(PUBLIC_IP, 443, false, 6_000),
            Err(EgressBlockedReason::NonTunnelEgress)
        );
        assert_eq!(guard.stats().blocked_non_tunnel, 1);

        // Stale heartbeat (> 30s) blocks egress.
        assert_eq!(
            guard.authorize_indexer_query(PUBLIC_IP, 443, true, 40_000),
            Err(EgressBlockedReason::TunnelStale)
        );
        assert_eq!(guard.stats().blocked_tunnel_stale, 1);
        assert_eq!(guard.qb_connection_status(40_000), "disconnected");

        // Heartbeat restores liveness.
        guard.heartbeat(40_000);
        assert!(guard
            .authorize_indexer_query(PUBLIC_IP, 443, true, 41_000)
            .is_ok());
        assert_eq!(guard.qb_connection_status(41_000), "firewalled");
    }

    #[test]
    fn dns_leak_and_anonymous_policy_enforcement() {
        let mut guard = VpnGuard::strict("wg0", "ch-zrh-01");
        guard.mark_tunnel_up(1_000);

        // Cleartext DNS & DoT outside tunnel are blocked.
        assert_eq!(
            guard.authorize(EgressKind::IndexerQuery, PUBLIC_IP, 53, false, 1_500),
            Err(EgressBlockedReason::DnsLeakBlocked)
        );
        assert_eq!(
            guard.authorize(EgressKind::IndexerQuery, PUBLIC_IP, 853, false, 1_500),
            Err(EgressBlockedReason::DnsLeakBlocked)
        );
        assert_eq!(guard.stats().blocked_dns_leak, 2);

        // Anonymous mode blocks DHT & PEX even when tunnel is up.
        assert_eq!(
            guard.authorize(EgressKind::DhtPacket, PUBLIC_IP, 6881, true, 1_600),
            Err(EgressBlockedReason::AnonymousPolicyDenied)
        );
        assert_eq!(
            guard.authorize(EgressKind::PexMessage, PUBLIC_IP, 6881, true, 1_600),
            Err(EgressBlockedReason::AnonymousPolicyDenied)
        );
        assert_eq!(guard.stats().blocked_anonymous_policy, 2);

        // Outbound payload leak detection.
        assert_eq!(
            guard.audit_outbound(b"User-Agent: Swingers/0.1.0", 1_700),
            Err(EgressBlockedReason::PayloadLeakDetected)
        );
        assert!(guard.audit_outbound(b"GET /announce HTTP/1.1\r\n", 1_700).is_ok());

        // Loopback admin webhook allowed even when tunnel is down.
        guard.mark_tunnel_down();
        let lo = guard
            .authorize(EgressKind::LocalLoopback, LOOPBACK_IP, 8096, false, 2_000)
            .unwrap();
        assert_eq!(lo.interface, "lo");
    }

    #[test]
    fn region_switch_blocks_until_reconnected() {
        let mut guard = VpnGuard::strict("wg0", "nl-ams-01");
        guard.mark_tunnel_up(1_000);
        assert!(guard
            .authorize_tracker_announce(PUBLIC_IP, 443, true, 1_500)
            .is_ok());

        guard.switch_region("se-sto-02", Some((Ip::V4([193, 138, 218, 1]), 51820)));
        assert_eq!(guard.state(), TunnelState::Reconnecting);
        assert_eq!(guard.region(), "se-sto-02");
        assert_eq!(guard.stats().region_switches, 1);
        assert_eq!(
            guard.authorize_tracker_announce(PUBLIC_IP, 443, true, 1_600),
            Err(EgressBlockedReason::TunnelDown)
        );

        guard.mark_tunnel_up(2_000);
        let permit = guard
            .authorize_tracker_announce(PUBLIC_IP, 443, true, 2_100)
            .unwrap();
        assert_eq!(permit.region, "se-sto-02");
    }
}
