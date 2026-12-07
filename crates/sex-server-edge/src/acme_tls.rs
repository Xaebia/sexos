// SPDX-License-Identifier: GPL-3.0-only
//! ACME TLS automatic certificate lifecycle state machine (`AcmeCertManager`).
//!
//! Tracks domain certificates across `Missing -> OrderPending -> ChallengeReady
//! { Http01 | Dns01 } -> Valid { not_after_unix } -> RenewalDue`, triggers
//! automatic renewal within 30 days of expiry, and serves exact HTTP-01
//! `/.well-known/acme-challenge/<token>` responses while refusing path traversal.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Seconds in one 24-hour day.
pub const SECONDS_PER_DAY: u64 = 86_400;

/// Default automatic renewal window: 30 days before `not_after_unix`.
pub const DEFAULT_RENEWAL_WINDOW_SECS: u64 = 30 * SECONDS_PER_DAY;

/// Exact RFC 8555 HTTP-01 challenge path prefix.
pub const HTTP01_WELL_KNOWN_PREFIX: &str = "/.well-known/acme-challenge/";

/// Active ACME domain validation challenge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcmeChallenge {
    /// RFC 8555 Section 8.3 HTTP-01 challenge.
    Http01 {
        token: String,
        key_authorization: String,
    },
    /// RFC 8555 Section 8.4 DNS-01 challenge.
    Dns01 {
        record_name: String,
        txt_value: String,
    },
}

/// Lifecycle state of a managed TLS certificate for a single domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertState {
    /// No certificate exists yet.
    Missing,
    /// ACME order created and awaiting challenge assignment.
    OrderPending { order_id: String, created_unix: u64 },
    /// Challenge provisioned and ready for CA verification.
    ChallengeReady {
        order_id: String,
        challenge: AcmeChallenge,
    },
    /// Valid certificate installed and active.
    Valid {
        cert_serial: String,
        issued_unix: u64,
        not_after_unix: u64,
    },
    /// Certificate is within the renewal window (default 30 days) or expired.
    RenewalDue {
        cert_serial: String,
        not_after_unix: u64,
    },
}

/// Errors produced by [`AcmeCertManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcmeError {
    /// Domain name is empty or contains invalid hostname characters.
    InvalidDomain,
    /// Requested state transition is not permitted from the current state.
    InvalidTransition,
    /// Challenge token or TXT record failed syntax validation.
    InvalidChallengeToken,
    /// HTTP-01 request path attempted directory traversal or illegal characters.
    PathTraversalRejected,
    /// No matching active HTTP-01 challenge was found for the requested host/token.
    ChallengeNotFound,
    /// Certificate validity window is malformed (`not_after_unix <= issued_unix`).
    InvalidValidityWindow,
}

/// Manages ACME certificate lifecycles, 30-day automatic renewal scheduling,
/// and HTTP-01 challenge serving for SexOS Server edge pods.
#[derive(Clone, Debug)]
pub struct AcmeCertManager {
    domains: BTreeMap<String, CertState>,
    renewal_window_secs: u64,
}

impl Default for AcmeCertManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AcmeCertManager {
    /// Creates a manager with the default 30-day renewal window.
    #[must_use]
    pub fn new() -> Self {
        Self {
            domains: BTreeMap::new(),
            renewal_window_secs: DEFAULT_RENEWAL_WINDOW_SECS,
        }
    }

    /// Creates a manager with a custom renewal window in seconds.
    #[must_use]
    pub fn with_renewal_window(renewal_window_secs: u64) -> Self {
        Self {
            domains: BTreeMap::new(),
            renewal_window_secs,
        }
    }

    /// Registers a domain in `CertState::Missing` if not already tracked.
    pub fn register_domain(&mut self, domain: &str) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain)?;
        self.domains.entry(norm).or_insert(CertState::Missing);
        Ok(())
    }

    /// Returns the current lifecycle state of `domain` (or `CertState::Missing` if untracked).
    #[must_use]
    pub fn state(&self, domain: &str) -> CertState {
        match normalize_domain(domain) {
            Ok(norm) => self.domains.get(&norm).cloned().unwrap_or(CertState::Missing),
            Err(_) => CertState::Missing,
        }
    }

    /// Transitions `Missing` or `RenewalDue` -> `OrderPending`.
    pub fn begin_order(
        &mut self,
        domain: &str,
        order_id: &str,
        now_unix: u64,
    ) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain)?;
        if order_id.is_empty() {
            return Err(AcmeError::InvalidChallengeToken);
        }
        let current = self.domains.get(&norm).cloned().unwrap_or(CertState::Missing);
        match current {
            CertState::Missing | CertState::RenewalDue { .. } => {
                self.domains.insert(
                    norm,
                    CertState::OrderPending {
                        order_id: order_id.to_string(),
                        created_unix: now_unix,
                    },
                );
                Ok(())
            }
            _ => Err(AcmeError::InvalidTransition),
        }
    }

    /// Transitions `OrderPending` -> `ChallengeReady { Http01 | Dns01 }`.
    pub fn set_challenge_ready(
        &mut self,
        domain: &str,
        challenge: AcmeChallenge,
    ) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain)?;
        validate_challenge(&challenge)?;

        let order_id = match self.domains.get(&norm) {
            Some(CertState::OrderPending { order_id, .. }) => order_id.clone(),
            _ => return Err(AcmeError::InvalidTransition),
        };

        self.domains
            .insert(norm, CertState::ChallengeReady { order_id, challenge });
        Ok(())
    }

    /// Transitions `ChallengeReady` -> `Valid { cert_serial, issued_unix, not_after_unix }`.
    pub fn complete_issuance(
        &mut self,
        domain: &str,
        cert_serial: &str,
        issued_unix: u64,
        not_after_unix: u64,
    ) -> Result<(), AcmeError> {
        let norm = normalize_domain(domain)?;
        if cert_serial.is_empty() {
            return Err(AcmeError::InvalidChallengeToken);
        }
        if not_after_unix <= issued_unix {
            return Err(AcmeError::InvalidValidityWindow);
        }
        if !matches!(self.domains.get(&norm), Some(CertState::ChallengeReady { .. })) {
            return Err(AcmeError::InvalidTransition);
        }

        self.domains.insert(
            norm,
            CertState::Valid {
                cert_serial: cert_serial.to_string(),
                issued_unix,
                not_after_unix,
            },
        );
        Ok(())
    }

    /// Scans all managed domains at `now_unix`, transitioning any `Valid` cert
    /// within `renewal_window_secs` (default 30 days) of expiry to `RenewalDue`.
    /// Returns the sorted list of all domains currently in `RenewalDue`.
    pub fn evaluate_renewals(&mut self, now_unix: u64) -> Vec<String> {
        let mut due = Vec::new();
        for (domain, state) in &mut self.domains {
            if let CertState::Valid {
                cert_serial,
                not_after_unix,
                ..
            } = state
            {
                let remaining = not_after_unix.saturating_sub(now_unix);
                if remaining <= self.renewal_window_secs {
                    *state = CertState::RenewalDue {
                        cert_serial: cert_serial.clone(),
                        not_after_unix: *not_after_unix,
                    };
                }
            }
            if matches!(state, CertState::RenewalDue { .. }) {
                due.push(domain.clone());
            }
        }
        due
    }

    /// Serves the exact HTTP-01 key authorization for `/.well-known/acme-challenge/<token>`.
    ///
    /// Explicitly rejects path traversal (`..`, backslashes, percent-encoded dots/slashes,
    /// NUL bytes, nested path segments) with [`AcmeError::PathTraversalRejected`].
    pub fn serve_http01_challenge(
        &self,
        host: &str,
        request_path: &str,
    ) -> Result<&str, AcmeError> {
        if contains_traversal_pattern(request_path) {
            return Err(AcmeError::PathTraversalRejected);
        }

        let Some(token) = request_path.strip_prefix(HTTP01_WELL_KNOWN_PREFIX) else {
            return Err(AcmeError::ChallengeNotFound);
        };

        if token.contains('/') || token.contains('.') || token.contains('\\') {
            return Err(AcmeError::PathTraversalRejected);
        }
        if !is_valid_acme_token(token) {
            return Err(AcmeError::InvalidChallengeToken);
        }

        let norm_host = normalize_host(host)?;
        match self.domains.get(&norm_host) {
            Some(CertState::ChallengeReady {
                challenge:
                    AcmeChallenge::Http01 {
                        token: expected,
                        key_authorization,
                    },
                ..
            }) if expected == token => Ok(key_authorization.as_str()),
            _ => Err(AcmeError::ChallengeNotFound),
        }
    }

    /// Returns the active DNS-01 `(record_name, txt_value)` pair for `domain`, if ready.
    #[must_use]
    pub fn dns01_record(&self, domain: &str) -> Option<(&str, &str)> {
        let norm = normalize_domain(domain).ok()?;
        match self.domains.get(&norm) {
            Some(CertState::ChallengeReady {
                challenge:
                    AcmeChallenge::Dns01 {
                        record_name,
                        txt_value,
                    },
                ..
            }) => Some((record_name.as_str(), txt_value.as_str())),
            _ => None,
        }
    }
}

fn normalize_host(raw: &str) -> Result<String, AcmeError> {
    let trimmed = raw.trim();
    let without_port = match trimmed.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => trimmed,
    };
    normalize_domain(without_port)
}

fn normalize_domain(raw: &str) -> Result<String, AcmeError> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(AcmeError::InvalidDomain);
    }
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with('.') || lowered.contains("..") {
        return Err(AcmeError::InvalidDomain);
    }
    for label in lowered.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(AcmeError::InvalidDomain);
        }
    }
    Ok(lowered)
}

fn validate_challenge(challenge: &AcmeChallenge) -> Result<(), AcmeError> {
    match challenge {
        AcmeChallenge::Http01 {
            token,
            key_authorization,
        } => {
            if !is_valid_acme_token(token) || key_authorization.is_empty() {
                return Err(AcmeError::InvalidChallengeToken);
            }
            Ok(())
        }
        AcmeChallenge::Dns01 {
            record_name,
            txt_value,
        } => {
            if !record_name.starts_with("_acme-challenge.")
                || txt_value.is_empty()
                || !txt_value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return Err(AcmeError::InvalidChallengeToken);
            }
            Ok(())
        }
    }
}

fn is_valid_acme_token(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= 128
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn contains_traversal_pattern(path: &str) -> bool {
    if path.contains("..") || path.contains('\\') || path.contains('\0') {
        return true;
    }
    let lower = path.to_ascii_lowercase();
    lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http01_full_lifecycle_and_exact_challenge_serving() {
        let mut mgr = AcmeCertManager::new();
        mgr.register_domain("edge.example.com").unwrap();
        assert_eq!(mgr.state("edge.example.com"), CertState::Missing);

        mgr.begin_order("edge.example.com", "ord-001", 1_700_000_000)
            .unwrap();
        assert!(matches!(
            mgr.state("edge.example.com"),
            CertState::OrderPending { .. }
        ));

        mgr.set_challenge_ready(
            "edge.example.com",
            AcmeChallenge::Http01 {
                token: "AbCdEf_1234-xyz".to_string(),
                key_authorization: "AbCdEf_1234-xyz.thumbprint99".to_string(),
            },
        )
        .unwrap();

        let body = mgr
            .serve_http01_challenge(
                "EDGE.EXAMPLE.COM:80",
                "/.well-known/acme-challenge/AbCdEf_1234-xyz",
            )
            .unwrap();
        assert_eq!(body, "AbCdEf_1234-xyz.thumbprint99");

        // Wrong token fails with ChallengeNotFound
        assert_eq!(
            mgr.serve_http01_challenge(
                "edge.example.com",
                "/.well-known/acme-challenge/wrong-token"
            ),
            Err(AcmeError::ChallengeNotFound)
        );

        let issued = 1_700_000_100;
        let not_after = issued + 90 * SECONDS_PER_DAY;
        mgr.complete_issuance("edge.example.com", "serial-01", issued, not_after)
            .unwrap();

        assert_eq!(
            mgr.state("edge.example.com"),
            CertState::Valid {
                cert_serial: "serial-01".to_string(),
                issued_unix: issued,
                not_after_unix: not_after,
            }
        );

        // Once issued, old challenge is no longer served
        assert_eq!(
            mgr.serve_http01_challenge(
                "edge.example.com",
                "/.well-known/acme-challenge/AbCdEf_1234-xyz"
            ),
            Err(AcmeError::ChallengeNotFound)
        );
    }

    #[test]
    fn dns01_lifecycle_and_txt_record_lookup() {
        let mut mgr = AcmeCertManager::new();
        mgr.begin_order("api.sexos.internal", "ord-dns-1", 1000)
            .unwrap();
        mgr.set_challenge_ready(
            "api.sexos.internal",
            AcmeChallenge::Dns01 {
                record_name: "_acme-challenge.api.sexos.internal".to_string(),
                txt_value: "dGVzdC1kaWdlc3Q_123".to_string(),
            },
        )
        .unwrap();

        assert_eq!(
            mgr.dns01_record("api.sexos.internal"),
            Some(("_acme-challenge.api.sexos.internal", "dGVzdC1kaWdlc3Q_123"))
        );

        mgr.complete_issuance("api.sexos.internal", "ser-dns", 1050, 1050 + 90 * SECONDS_PER_DAY)
            .unwrap();
        assert_eq!(mgr.dns01_record("api.sexos.internal"), None);
    }

    #[test]
    fn automatic_renewal_triggers_within_30_days_of_expiry() {
        let mut mgr = AcmeCertManager::new();
        let issued = 1_000_000;
        let not_after = issued + 90 * SECONDS_PER_DAY;

        mgr.begin_order("app.example.com", "ord-1", issued).unwrap();
        mgr.set_challenge_ready(
            "app.example.com",
            AcmeChallenge::Http01 {
                token: "tok1".to_string(),
                key_authorization: "tok1.key".to_string(),
            },
        )
        .unwrap();
        mgr.complete_issuance("app.example.com", "ser-1", issued, not_after)
            .unwrap();

        // 31 days before expiry: still Valid, not due yet
        let day_59 = not_after - 31 * SECONDS_PER_DAY;
        assert!(mgr.evaluate_renewals(day_59).is_empty());
        assert!(matches!(mgr.state("app.example.com"), CertState::Valid { .. }));

        // Exactly 30 days before expiry: transitions to RenewalDue
        let day_60 = not_after - 30 * SECONDS_PER_DAY;
        let due = mgr.evaluate_renewals(day_60);
        assert_eq!(due, alloc::vec!["app.example.com".to_string()]);
        assert_eq!(
            mgr.state("app.example.com"),
            CertState::RenewalDue {
                cert_serial: "ser-1".to_string(),
                not_after_unix: not_after,
            }
        );

        // Can immediately begin a new renewal order from RenewalDue
        mgr.begin_order("app.example.com", "ord-2", day_60 + 10)
            .unwrap();
        assert!(matches!(
            mgr.state("app.example.com"),
            CertState::OrderPending { .. }
        ));
    }

    #[test]
    fn http01_refuses_path_traversal_attacks() {
        let mut mgr = AcmeCertManager::new();
        mgr.begin_order("edge.example.com", "ord-1", 100).unwrap();
        mgr.set_challenge_ready(
            "edge.example.com",
            AcmeChallenge::Http01 {
                token: "valid_token".to_string(),
                key_authorization: "valid_token.auth".to_string(),
            },
        )
        .unwrap();

        let attacks = [
            "/.well-known/acme-challenge/../../etc/passwd",
            "/.well-known/acme-challenge/valid_token/../secret",
            "/.well-known/acme-challenge/%2e%2e/secret",
            "/.well-known/acme-challenge/%2E%2E%2Fsecret",
            "/.well-known/acme-challenge/..\\secret",
            "/.well-known/acme-challenge/sub/dir",
            "/.well-known/acme-challenge/token.ext",
            "/.well-known/acme-challenge/tok\0en",
        ];

        for path in attacks {
            assert_eq!(
                mgr.serve_http01_challenge("edge.example.com", path),
                Err(AcmeError::PathTraversalRejected),
                "expected PathTraversalRejected for {path}"
            );
        }
    }

    #[test]
    fn invalid_state_transitions_are_rejected() {
        let mut mgr = AcmeCertManager::new();
        mgr.register_domain("bad.example.com").unwrap();

        // Cannot set challenge before begin_order
        assert_eq!(
            mgr.set_challenge_ready(
                "bad.example.com",
                AcmeChallenge::Http01 {
                    token: "t1".to_string(),
                    key_authorization: "t1.k".to_string(),
                }
            ),
            Err(AcmeError::InvalidTransition)
        );

        // Cannot complete issuance before ChallengeReady
        mgr.begin_order("bad.example.com", "o1", 10).unwrap();
        assert_eq!(
            mgr.complete_issuance("bad.example.com", "s1", 10, 1000),
            Err(AcmeError::InvalidTransition)
        );

        // Cannot begin another order while already OrderPending
        assert_eq!(
            mgr.begin_order("bad.example.com", "o2", 11),
            Err(AcmeError::InvalidTransition)
        );
    }

    #[test]
    fn rejects_invalid_domains_and_malformed_validity_window() {
        let mut mgr = AcmeCertManager::new();
        assert_eq!(mgr.register_domain(""), Err(AcmeError::InvalidDomain));
        assert_eq!(mgr.register_domain("-bad.com"), Err(AcmeError::InvalidDomain));
        assert_eq!(mgr.register_domain("a..b.com"), Err(AcmeError::InvalidDomain));
        assert_eq!(mgr.register_domain("bad/host"), Err(AcmeError::InvalidDomain));

        mgr.begin_order("ok.example.com", "o1", 100).unwrap();
        mgr.set_challenge_ready(
            "ok.example.com",
            AcmeChallenge::Http01 {
                token: "tok".to_string(),
                key_authorization: "tok.auth".to_string(),
            },
        )
        .unwrap();
        assert_eq!(
            mgr.complete_issuance("ok.example.com", "s1", 500, 500),
            Err(AcmeError::InvalidValidityWindow)
        );
    }
}
