// SPDX-License-Identifier: GPL-3.0-only
//! # `sex-edge` — SexOS Server Edition Engine 1
//!
//! Unified, non-POSIX, `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) Edge/Ingress,
//! DNS/Ad-Blocking (`sexdns`), Reverse Proxy, TLS 1.3 SNI + ACME v2 Auto-Cert,
//! Multi-Tailnet Coordinator (`Headscale`), and STUN/TURN (`coturn`) Engine.
//!
//! Designed to replace `caddy` + 4 custom proxies + `AdGuardHome` + `headscale` (×2)
//! + `headplane` + `coturn` (~1.8 GiB Linux RAM -> ~22–38 MiB native SexOS RAM) by
//! composing existing SexOS `#![no_std]` protocol crates (`sex-http`, `sex-shields`,
//! `sex-wg`, `sex-ice`) without any OS/container plumbing or I/O coupling.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod acme;
pub mod coord;
pub mod dns;
pub mod mdns;
pub mod multipass_auth;
pub mod router;
pub mod rustdesk;
mod util;

#[cfg(test)]
mod tests;

use acme::{AcmeEngine, AcmeError, CertStore, ChallengeKind};
use alloc::string::String;
use alloc::vec;
use coord::{DerpRelay, TailnetCoordinator, TurnServer};
use core::net::IpAddr;
use dns::{DnsEngine, DnsError, DnsOutcome, ZoneScope};
use mdns::{MdnsResponder, DEFAULT_MDNS_DOMAIN};
use router::{HttpRequest, HttpResponse, RouteDecision, RouteRule, Router, RouterError, ShibariVerifier, TlsMode};
use rustdesk::RustDeskEngine;

/// Unified top-level facade for SexOS Server Edition Engine 1 (`sex-edge`).
///
/// Wires together all subsystems so cross-cutting edge flows work zero-copy
/// in a single address space:
/// - ACME HTTP-01 challenges are answered directly by [`Router::route`].
/// - ACME DNS-01 `_acme-challenge.*` TXT queries are answered directly by [`DnsEngine::handle_query`].
/// - Dashboard Workspace route registrations can atomically update `router`, `dns`, and `acme`.
/// - Multi-tailnet coordinator, DERP data-plane relay, STUN/TURN, mDNS (`*.zima.lan`), and RustDesk (`hbbs`/`hbbr`).
pub struct EdgeEngine {
    pub router: Router,
    pub dns: DnsEngine,
    pub mdns: MdnsResponder,
    pub certs: CertStore,
    pub acme: AcmeEngine,
    pub coord: TailnetCoordinator,
    pub derp: DerpRelay,
    pub turn: TurnServer,
    pub rustdesk: RustDeskEngine,
}

impl EdgeEngine {
    /// Creates a new `EdgeEngine` with configured ACME directory, TURN relay parameters,
    /// DNS cache capacity, and telemetry ring size.
    pub fn new(
        acme_directory_url: impl Into<String>,
        acme_jwk_thumbprint: impl Into<String>,
        turn_realm: impl Into<String>,
        turn_nonce: impl Into<String>,
        turn_relay_ip: IpAddr,
        dns_cache_capacity: usize,
        dns_telemetry_capacity: usize,
    ) -> Self {
        let derp_key = sex_wg::public_key(&[0x42u8; 32]);
        let mdns = match turn_relay_ip {
            IpAddr::V4(v4) => MdnsResponder::with_zima_defaults(v4.octets()),
            IpAddr::V6(_) => MdnsResponder::new(DEFAULT_MDNS_DOMAIN),
        };
        Self {
            router: Router::new(),
            dns: DnsEngine::new(dns_cache_capacity, dns_telemetry_capacity),
            mdns,
            certs: CertStore::new(),
            acme: AcmeEngine::new(acme_directory_url, acme_jwk_thumbprint),
            coord: TailnetCoordinator::new(),
            derp: DerpRelay::new(derp_key),
            turn: TurnServer::new(turn_realm, turn_nonce, turn_relay_ip, 49152, 65535),
            rustdesk: RustDeskEngine::narwal_default("rustdesk.zima.lan", None),
        }
    }

    /// Routes an incoming HTTP request through [`Router`] with integrated ACME HTTP-01 support.
    pub fn route_request(
        &mut self,
        req: &HttpRequest,
        shibari: Option<&dyn ShibariVerifier>,
        now_ms: u64,
    ) -> RouteDecision {
        self.router
            .route(req, Some(&self.acme), shibari, now_ms)
    }

    /// Applies response header middleware, HSTS, and native HTML/CSS transforms for `route_id`.
    pub fn transform_response(&self, route_id: &str, resp: &mut HttpResponse) -> bool {
        self.router.apply_response_middleware(route_id, resp)
    }

    /// Handles an incoming wire DNS query through [`DnsEngine`] with integrated ACME DNS-01 support.
    pub fn handle_dns_query(
        &mut self,
        wire: &[u8],
        scope: ZoneScope,
        now_ms: u64,
    ) -> Result<DnsOutcome, DnsError> {
        self.dns
            .handle_query(wire, scope, Some(&self.acme), now_ms)
    }

    /// Atomic Dashboard Workspace binding: installs `rule` into [`Router`], optionally publishes
    /// a split-horizon `A` record in [`DnsEngine`], and if `rule.tls_mode == TlsMode::Acme`
    /// and no valid cert exists in [`CertStore`], opens an ACME order automatically.
    pub fn register_service_route(
        &mut self,
        rule: RouteRule,
        tailnet_ipv4: Option<[u8; 4]>,
        now_secs: u64,
    ) -> Result<Option<u64>, RegisterRouteError> {
        let host = rule.host.clone();
        let tls_mode = rule.tls_mode;
        self.router
            .add_route(rule)
            .map_err(RegisterRouteError::Router)?;

        if let Some(ip) = tailnet_ipv4 {
            self.dns.zones.add_a(ZoneScope::Tailnet, &host, ip, 60);
        }

        if tls_mode == TlsMode::Acme && self.certs.resolve_valid_sni(Some(&host), now_secs).is_none()
        {
            let kind = if host.starts_with("*.") {
                ChallengeKind::Dns01
            } else {
                ChallengeKind::Http01
            };
            let order_id = self
                .acme
                .create_order(vec![host], kind, now_secs)
                .map_err(RegisterRouteError::Acme)?;
            return Ok(Some(order_id));
        }

        Ok(None)
    }
}

/// Errors returned by [`EdgeEngine::register_service_route`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegisterRouteError {
    Router(RouterError),
    Acme(AcmeError),
}
