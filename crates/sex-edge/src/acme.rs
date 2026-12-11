// SPDX-License-Identifier: GPL-3.0-only
//! TLS 1.3 SNI Certificate Store & ACME v2 Auto-Cert Engine (RFC 8555).
//!
//! Replaces Caddy's automatic HTTPS certificate manager in `#![no_std]` + `alloc`:
//! - [`CertStore`]: SNI lookup (exact + RFC 6125 wildcard via `sex_http::tls13_trust_hsts::match_san_dns`),
//!   expiry tracking, and zero-downtime hot-swap with monotonic generation numbers.
//! - [`AcmeEngine`]: RFC 8555 order & challenge state machine supporting both:
//!   - **HTTP-01**: exposes `/.well-known/acme-challenge/<token>` key-authorization directly
//!     to [`crate::router::Router`].
//!   - **DNS-01**: computes `base64url(SHA-256(key_authorization))` (using `sex_http`'s FIPS 180-4
//!     SHA-256) and exposes `_acme-challenge.<domain>` TXT records directly to [`crate::dns::DnsEngine`].

use crate::util::{base64url_encode, normalize_domain};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_http::tls13_trust_hsts::{match_san_dns, sha256, AlpnProtocol};

/// Default renewal window: 30 days (in seconds) before `not_after`.
pub const DEFAULT_RENEW_BEFORE_SECS: u64 = 30 * 24 * 3600;

/// Errors returned by ACME order/challenge state transitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcmeError {
    EmptyDomains,
    OrderNotFound(u64),
    ChallengeNotFound { order_id: u64, domain: String },
    InvalidState { expected: &'static str, actual: AcmeOrderState },
}

/// An active TLS certificate installed in [`CertStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertEntry {
    /// Primary identifier (canonical domain or wildcard pattern, e.g. `*.narwallagram.com`).
    pub primary_domain: String,
    /// Subject Alternative Name DNS entries covered by this certificate.
    pub san_dns: Vec<String>,
    /// DER-encoded certificate chain (leaf first).
    pub cert_chain_der: Vec<Vec<u8>>,
    /// Opaque private key handle or encrypted/DER key bytes (owned by caller/shibari).
    pub key_material: Vec<u8>,
    /// Validity start timestamp (Unix seconds).
    pub not_before: u64,
    /// Validity end timestamp (Unix seconds).
    pub not_after: u64,
    /// Supported ALPN protocols (typically `[H2, Http11]` or `[H3, H2, Http11]`).
    pub alpn: Vec<AlpnProtocol>,
    /// Optional stapled OCSP response bytes.
    pub ocsp_staple: Option<Vec<u8>>,
    /// Monotonic hot-swap generation assigned by [`CertStore`].
    pub generation: u64,
}

impl CertEntry {
    /// Returns `true` if `now_secs` falls within `[not_before, not_after]`.
    pub fn is_valid_at(&self, now_secs: u64) -> bool {
        now_secs >= self.not_before && now_secs <= self.not_after
    }

    /// Returns `true` if this certificate expires within `renew_before_secs` of `now_secs`.
    pub fn needs_renewal(&self, now_secs: u64, renew_before_secs: u64) -> bool {
        now_secs.saturating_add(renew_before_secs) >= self.not_after
    }

    /// Returns `true` if any SAN entry matches `hostname` (exact or RFC 6125 wildcard).
    pub fn matches_sni(&self, hostname: &str) -> bool {
        let host = normalize_domain(hostname);
        if host.is_empty() {
            return false;
        }
        self.san_dns.iter().any(|san| match_san_dns(san, &host))
    }
}

/// SNI-indexed certificate store supporting zero-downtime hot-swap and expiry tracking.
#[derive(Clone, Debug, Default)]
pub struct CertStore {
    exact: BTreeMap<String, CertEntry>,
    wildcards: BTreeMap<String, CertEntry>,
    fallback: Option<CertEntry>,
    generation: u64,
    hot_swap_count: u64,
}

impl CertStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs or zero-downtime hot-swaps a certificate into the store.
    /// Returns the new monotonic generation number.
    pub fn install_or_swap(&mut self, mut cert: CertEntry) -> u64 {
        self.generation = self.generation.saturating_add(1);
        cert.generation = self.generation;

        let primary = normalize_domain(&cert.primary_domain);
        cert.primary_domain = primary.clone();
        if cert.san_dns.is_empty() {
            cert.san_dns.push(primary.clone());
        } else {
            for san in &mut cert.san_dns {
                *san = normalize_domain(san);
            }
        }

        let mut swapped = false;
        for san in &cert.san_dns {
            if san.starts_with("*.") {
                if self.wildcards.insert(san.clone(), cert.clone()).is_some() {
                    swapped = true;
                }
            } else if self.exact.insert(san.clone(), cert.clone()).is_some() {
                swapped = true;
            }
        }
        if swapped {
            self.hot_swap_count = self.hot_swap_count.saturating_add(1);
        }
        self.generation
    }

    /// Sets an optional default fallback certificate when SNI is absent or unmatched.
    pub fn set_fallback(&mut self, mut cert: CertEntry) -> u64 {
        self.generation = self.generation.saturating_add(1);
        cert.generation = self.generation;
        if self.fallback.replace(cert).is_some() {
            self.hot_swap_count = self.hot_swap_count.saturating_add(1);
        }
        self.generation
    }

    /// Removes all index entries whose `primary_domain` equals `domain`.
    pub fn remove_domain(&mut self, domain: &str) -> bool {
        let key = normalize_domain(domain);
        let before = self.exact.len() + self.wildcards.len();
        self.exact.retain(|k, v| k != &key && v.primary_domain != key);
        self.wildcards
            .retain(|k, v| k != &key && v.primary_domain != key);
        (self.exact.len() + self.wildcards.len()) < before
    }

    /// Resolves the best certificate for TLS 1.3 SNI `server_name`.
    /// Preference: exact SAN match > RFC 6125 wildcard SAN match > fallback certificate.
    pub fn resolve_sni(&self, server_name: Option<&str>) -> Option<&CertEntry> {
        if let Some(sni) = server_name {
            let host = normalize_domain(sni);
            if let Some(cert) = self.exact.get(&host) {
                return Some(cert);
            }
            for (pattern, cert) in &self.wildcards {
                if match_san_dns(pattern, &host) {
                    return Some(cert);
                }
            }
        }
        self.fallback.as_ref()
    }

    /// Resolves a certificate for `server_name` only if it is valid at `now_secs`.
    pub fn resolve_valid_sni(&self, server_name: Option<&str>, now_secs: u64) -> Option<&CertEntry> {
        self.resolve_sni(server_name)
            .filter(|c| c.is_valid_at(now_secs))
    }

    /// Returns deduplicated primary domains whose installed certs need renewal at `now_secs`.
    pub fn domains_needing_renewal(&self, now_secs: u64, renew_before_secs: u64) -> Vec<String> {
        let mut out = Vec::new();
        for cert in self.exact.values().chain(self.wildcards.values()) {
            if cert.needs_renewal(now_secs, renew_before_secs)
                && !out.iter().any(|d| d == &cert.primary_domain)
            {
                out.push(cert.primary_domain.clone());
            }
        }
        out
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn hot_swap_count(&self) -> u64 {
        self.hot_swap_count
    }

    pub fn len(&self) -> usize {
        self.exact.len() + self.wildcards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty() && self.wildcards.is_empty()
    }
}

/// Supported ACME v2 challenge types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChallengeKind {
    /// RFC 8555 §8.3: served at `http://<domain>/.well-known/acme-challenge/<token>`.
    Http01,
    /// RFC 8555 §8.4: served as TXT record at `_acme-challenge.<domain>`.
    Dns01,
}

/// Lifecycle state of an individual ACME authorization challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChallengeState {
    Pending,
    Processing,
    Valid,
    Invalid,
}

/// Lifecycle state of an ACME v2 certificate order (RFC 8555 §7.1.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcmeOrderState {
    Pending,
    Ready,
    Processing,
    Valid,
    Invalid,
}

/// A single domain challenge within an [`AcmeOrder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcmeChallenge {
    pub domain: String,
    pub kind: ChallengeKind,
    pub token: String,
    pub key_authorization: String,
    /// For `Dns01`, `_acme-challenge.<base_domain>`; for `Http01`, `None`.
    pub dns_record_name: Option<String>,
    /// For `Dns01`, `base64url(SHA-256(key_authorization))`; for `Http01`, `None`.
    pub dns_txt_value: Option<String>,
    pub state: ChallengeState,
}

/// An ACME v2 certificate order tracked by [`AcmeEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcmeOrder {
    pub id: u64,
    pub domains: Vec<String>,
    pub state: AcmeOrderState,
    pub challenges: Vec<AcmeChallenge>,
    pub created_at_secs: u64,
    pub updated_at_secs: u64,
    pub error_detail: Option<String>,
}

/// Computes the RFC 8555 §8.1 key authorization string: `<token>.<jwk_thumbprint>`.
pub fn compute_key_authorization(token: &str, jwk_thumbprint: &str) -> String {
    format!("{token}.{jwk_thumbprint}")
}

/// Computes the RFC 8555 §8.4 DNS-01 TXT value: `base64url(SHA-256(key_authorization))`.
pub fn compute_dns01_txt_value(key_authorization: &str) -> String {
    let digest = sha256(key_authorization.as_bytes());
    base64url_encode(&digest)
}

/// Returns the `_acme-challenge.<base_domain>` FQDN for a domain or wildcard (`*.example.com`).
pub fn dns01_record_name(domain: &str) -> String {
    let norm = normalize_domain(domain);
    let base = norm.strip_prefix("*.").unwrap_or(&norm);
    format!("_acme-challenge.{base}")
}

/// ACME v2 order & challenge state machine with direct hooks for [`crate::router::Router`]
/// (HTTP-01) and [`crate::dns::DnsEngine`] (DNS-01).
#[derive(Clone, Debug)]
pub struct AcmeEngine {
    pub directory_url: String,
    pub account_jwk_thumbprint: String,
    next_order_id: u64,
    orders: BTreeMap<u64, AcmeOrder>,
    /// Active HTTP-01 challenges: `token -> key_authorization`.
    http01_tokens: BTreeMap<String, String>,
    /// Active DNS-01 challenges: `_acme-challenge.<domain> -> Vec<txt_value>`.
    dns01_records: BTreeMap<String, Vec<String>>,
}

impl AcmeEngine {
    /// Creates a new ACME v2 engine for `directory_url` and account JWK thumbprint.
    pub fn new(directory_url: impl Into<String>, account_jwk_thumbprint: impl Into<String>) -> Self {
        Self {
            directory_url: directory_url.into(),
            account_jwk_thumbprint: account_jwk_thumbprint.into(),
            next_order_id: 1,
            orders: BTreeMap::new(),
            http01_tokens: BTreeMap::new(),
            dns01_records: BTreeMap::new(),
        }
    }

    /// Creates a new ACME order for `domains` using `kind` (`Http01` or `Dns01`).
    ///
    /// Automatically computes deterministic per-challenge tokens (caller may override via
    /// [`Self::set_challenge_token`] when using server-issued ACME nonces/tokens) and
    /// immediately publishes HTTP-01 / DNS-01 challenge responses.
    pub fn create_order(
        &mut self,
        domains: Vec<String>,
        kind: ChallengeKind,
        now_secs: u64,
    ) -> Result<u64, AcmeError> {
        if domains.is_empty() {
            return Err(AcmeError::EmptyDomains);
        }
        let order_id = self.next_order_id;
        self.next_order_id = self.next_order_id.saturating_add(1);

        let mut norm_domains = Vec::with_capacity(domains.len());
        let mut challenges = Vec::with_capacity(domains.len());

        for (idx, raw) in domains.into_iter().enumerate() {
            let domain = normalize_domain(&raw);
            if domain.is_empty() {
                continue;
            }
            // Wildcards require DNS-01 per RFC 8555 §8.3.
            let effective_kind = if domain.starts_with("*.") {
                ChallengeKind::Dns01
            } else {
                kind
            };
            let seed = format!("{order_id}:{idx}:{domain}:{now_secs}");
            let token = base64url_encode(&sha256(seed.as_bytes()));
            let challenge = self.build_and_publish_challenge(domain.clone(), effective_kind, token);
            norm_domains.push(domain);
            challenges.push(challenge);
        }

        if norm_domains.is_empty() {
            return Err(AcmeError::EmptyDomains);
        }

        let order = AcmeOrder {
            id: order_id,
            domains: norm_domains,
            state: AcmeOrderState::Pending,
            challenges,
            created_at_secs: now_secs,
            updated_at_secs: now_secs,
            error_detail: None,
        };
        self.orders.insert(order_id, order);
        Ok(order_id)
    }

    /// Replaces the challenge token for `(order_id, domain)` with the ACME CA's server-issued
    /// token and re-publishes the HTTP-01 or DNS-01 responder entry.
    pub fn set_challenge_token(
        &mut self,
        order_id: u64,
        domain: &str,
        new_token: impl Into<String>,
        now_secs: u64,
    ) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain);
        let new_token = new_token.into();

        // Remove old published entry first.
        let old = {
            let order = self
                .orders
                .get(&order_id)
                .ok_or(AcmeError::OrderNotFound(order_id))?;
            if order.state != AcmeOrderState::Pending {
                return Err(AcmeError::InvalidState {
                    expected: "Pending",
                    actual: order.state,
                });
            }
            order
                .challenges
                .iter()
                .find(|c| c.domain == norm)
                .cloned()
                .ok_or_else(|| AcmeError::ChallengeNotFound {
                    order_id,
                    domain: norm.clone(),
                })?
        };
        self.unpublish_challenge(&old);

        let updated = self.build_and_publish_challenge(old.domain, old.kind, new_token);
        let order = self.orders.get_mut(&order_id).unwrap();
        if let Some(slot) = order.challenges.iter_mut().find(|c| c.domain == norm) {
            *slot = updated;
        }
        order.updated_at_secs = now_secs;
        Ok(())
    }

    /// Marks a domain's challenge as `Processing` (e.g. after notifying the ACME CA to validate).
    pub fn mark_challenge_processing(
        &mut self,
        order_id: u64,
        domain: &str,
        now_secs: u64,
    ) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain);
        let order = self
            .orders
            .get_mut(&order_id)
            .ok_or(AcmeError::OrderNotFound(order_id))?;
        let ch = order
            .challenges
            .iter_mut()
            .find(|c| c.domain == norm)
            .ok_or(AcmeError::ChallengeNotFound {
                order_id,
                domain: norm,
            })?;
        ch.state = ChallengeState::Processing;
        order.updated_at_secs = now_secs;
        Ok(())
    }

    /// Marks a domain's challenge as `Valid`. Once all challenges in the order are `Valid`,
    /// the order transitions automatically from `Pending` -> `Ready`.
    pub fn mark_challenge_valid(
        &mut self,
        order_id: u64,
        domain: &str,
        now_secs: u64,
    ) -> Result<AcmeOrderState, AcmeError> {
        let norm = normalize_domain(domain);
        let order = self
            .orders
            .get_mut(&order_id)
            .ok_or(AcmeError::OrderNotFound(order_id))?;
        if order.state != AcmeOrderState::Pending {
            return Err(AcmeError::InvalidState {
                expected: "Pending",
                actual: order.state,
            });
        }
        let ch = order
            .challenges
            .iter_mut()
            .find(|c| c.domain == norm)
            .ok_or(AcmeError::ChallengeNotFound {
                order_id,
                domain: norm,
            })?;
        ch.state = ChallengeState::Valid;
        if order
            .challenges
            .iter()
            .all(|c| c.state == ChallengeState::Valid)
        {
            order.state = AcmeOrderState::Ready;
        }
        order.updated_at_secs = now_secs;
        Ok(order.state)
    }

    /// Transitions a `Ready` order into `Processing` (CSR submitted to ACME finalize URL).
    pub fn finalize_order(&mut self, order_id: u64, now_secs: u64) -> Result<(), AcmeError> {
        let order = self
            .orders
            .get_mut(&order_id)
            .ok_or(AcmeError::OrderNotFound(order_id))?;
        if order.state != AcmeOrderState::Ready {
            return Err(AcmeError::InvalidState {
                expected: "Ready",
                actual: order.state,
            });
        }
        order.state = AcmeOrderState::Processing;
        order.updated_at_secs = now_secs;
        Ok(())
    }

    /// Completes a `Processing` order: transitions to `Valid`, zero-downtime hot-swaps the
    /// issued [`CertEntry`] into `store`, and cleans up active HTTP-01/DNS-01 challenges.
    pub fn complete_order(
        &mut self,
        order_id: u64,
        cert: CertEntry,
        store: &mut CertStore,
        now_secs: u64,
    ) -> Result<u64, AcmeError> {
        let challenges_to_clear = {
            let order = self
                .orders
                .get_mut(&order_id)
                .ok_or(AcmeError::OrderNotFound(order_id))?;
            if order.state != AcmeOrderState::Processing {
                return Err(AcmeError::InvalidState {
                    expected: "Processing",
                    actual: order.state,
                });
            }
            order.state = AcmeOrderState::Valid;
            order.updated_at_secs = now_secs;
            order.challenges.clone()
        };
        for ch in &challenges_to_clear {
            self.unpublish_challenge(ch);
        }
        Ok(store.install_or_swap(cert))
    }

    /// Marks an order as `Invalid` and cleans up its published challenges.
    pub fn fail_order(
        &mut self,
        order_id: u64,
        reason: impl Into<String>,
        now_secs: u64,
    ) -> Result<(), AcmeError> {
        let challenges_to_clear = {
            let order = self
                .orders
                .get_mut(&order_id)
                .ok_or(AcmeError::OrderNotFound(order_id))?;
            order.state = AcmeOrderState::Invalid;
            order.error_detail = Some(reason.into());
            order.updated_at_secs = now_secs;
            for ch in &mut order.challenges {
                if ch.state != ChallengeState::Valid {
                    ch.state = ChallengeState::Invalid;
                }
            }
            order.challenges.clone()
        };
        for ch in &challenges_to_clear {
            self.unpublish_challenge(ch);
        }
        Ok(())
    }

    /// Automatically opens renewal orders for any certificates in `store` expiring within
    /// `renew_before_secs` that do not already have an active in-flight order.
    pub fn schedule_renewals(
        &mut self,
        store: &CertStore,
        default_kind: ChallengeKind,
        now_secs: u64,
        renew_before_secs: u64,
    ) -> Vec<u64> {
        let due = store.domains_needing_renewal(now_secs, renew_before_secs);
        let mut created = Vec::new();
        for domain in due {
            let already_active = self.orders.values().any(|o| {
                matches!(
                    o.state,
                    AcmeOrderState::Pending | AcmeOrderState::Ready | AcmeOrderState::Processing
                ) && o.domains.iter().any(|d| d == &domain)
            });
            if !already_active {
                if let Ok(id) = self.create_order(alloc::vec![domain], default_kind, now_secs) {
                    created.push(id);
                }
            }
        }
        created
    }

    /// HTTP-01 responder hook for [`crate::router::Router`]: returns the key authorization
    /// for `/.well-known/acme-challenge/<token>` if active.
    pub fn http01_response(&self, token: &str) -> Option<&str> {
        self.http01_tokens.get(token).map(|s| s.as_str())
    }

    /// DNS-01 responder hook for [`crate::dns::DnsEngine`]: returns all active TXT values
    /// for `_acme-challenge.<domain>`.
    pub fn dns01_txt_records(&self, fqdn: &str) -> &[String] {
        let key = normalize_domain(fqdn);
        self.dns01_records
            .get(&key)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Returns all currently published DNS-01 `_acme-challenge.*` TXT entries.
    pub fn all_dns01_records(&self) -> &BTreeMap<String, Vec<String>> {
        &self.dns01_records
    }

    pub fn order(&self, order_id: u64) -> Option<&AcmeOrder> {
        self.orders.get(&order_id)
    }

    pub fn active_http01_count(&self) -> usize {
        self.http01_tokens.len()
    }

    pub fn active_dns01_count(&self) -> usize {
        self.dns01_records.values().map(|v| v.len()).sum()
    }

    fn build_and_publish_challenge(
        &mut self,
        domain: String,
        kind: ChallengeKind,
        token: String,
    ) -> AcmeChallenge {
        let key_authorization = compute_key_authorization(&token, &self.account_jwk_thumbprint);
        match kind {
            ChallengeKind::Http01 => {
                self.http01_tokens
                    .insert(token.clone(), key_authorization.clone());
                AcmeChallenge {
                    domain,
                    kind,
                    token,
                    key_authorization,
                    dns_record_name: None,
                    dns_txt_value: None,
                    state: ChallengeState::Pending,
                }
            }
            ChallengeKind::Dns01 => {
                let record_name = dns01_record_name(&domain);
                let txt_value = compute_dns01_txt_value(&key_authorization);
                let entry = self.dns01_records.entry(record_name.clone()).or_default();
                if !entry.iter().any(|v| v == &txt_value) {
                    entry.push(txt_value.clone());
                }
                AcmeChallenge {
                    domain,
                    kind,
                    token,
                    key_authorization,
                    dns_record_name: Some(record_name),
                    dns_txt_value: Some(txt_value),
                    state: ChallengeState::Pending,
                }
            }
        }
    }

    fn unpublish_challenge(&mut self, ch: &AcmeChallenge) {
        match ch.kind {
            ChallengeKind::Http01 => {
                self.http01_tokens.remove(&ch.token);
            }
            ChallengeKind::Dns01 => {
                if let (Some(name), Some(val)) = (&ch.dns_record_name, &ch.dns_txt_value) {
                    if let Some(list) = self.dns01_records.get_mut(name) {
                        list.retain(|v| v != val);
                        if list.is_empty() {
                            self.dns01_records.remove(name);
                        }
                    }
                }
            }
        }
    }

    /// Convenience helper for converting a simple label into an owned `String` in `no_std`.
    pub fn directory(&self) -> String {
        self.directory_url.to_string()
    }
}
