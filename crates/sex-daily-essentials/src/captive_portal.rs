//! Captive-portal connectivity probe evaluation and strict login URL sanitization.
//!
//! Before handing any portal redirect URL to a sandboxed Kaleidoscope login tab,
//! [`CaptivePortalDetector`] enforces strict scheme, character, CRLF, host, and
//! length invariants so hostile hotel/airport Wi-Fi networks cannot inject
//! `javascript:`, `file:`, `data:`, header-splitting CRLFs, or oversized URLs.

use alloc::string::String;

/// Maximum permitted length of a sanitized captive-portal login URL in bytes.
pub const MAX_LOGIN_URL_BYTES: usize = 1024;

/// Default connectivity check URL (RFC 8910 / standard 204 endpoint pattern).
pub const DEFAULT_PROBE_URL: &str = "http://connectivity.sexos.org/generate_204";

/// Reason a candidate captive-portal login URL was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UrlSanitizeError {
    /// Candidate URL is empty.
    Empty,
    /// Candidate URL exceeds [`MAX_LOGIN_URL_BYTES`] (1024 bytes).
    TooLong { len: usize, max: usize },
    /// Candidate URL contains raw or percent-encoded CR/LF injection sequences.
    CrlfInjection,
    /// Candidate URL contains ASCII control characters, whitespace, or non-ASCII bytes.
    ControlOrInvalidChar,
    /// Candidate URL does not use an explicit `http://` or `https://` scheme.
    DisallowedScheme,
    /// Candidate URL has no host authority after the scheme separator.
    MissingHost,
    /// Candidate URL authority contains a disallowed character (e.g. backslash).
    InvalidAuthority,
}

/// Result of evaluating a single HTTP connectivity probe response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortalStatus {
    /// Endpoint returned `204 No Content`: direct internet reachability confirmed.
    ClearInternet,
    /// Captive portal intercepted the probe and produced a sanitized login URL.
    CaptivePortalDetected { login_url: String },
    /// Captive portal intercepted the probe, but the supplied login URL failed sanitization.
    UnsafeLoginUrl(UrlSanitizeError),
    /// Response neither confirmed internet nor yielded a captive-portal redirect/body.
    ProbeInconclusive { status_code: u16 },
}

/// Minimal HTTP response snapshot produced by the connectivity probe client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeResponse<'a> {
    pub status_code: u16,
    pub location: Option<&'a str>,
    pub body: &'a [u8],
}

impl<'a> ProbeResponse<'a> {
    /// Construct a new probe response snapshot.
    pub const fn new(status_code: u16, location: Option<&'a str>, body: &'a [u8]) -> Self {
        Self {
            status_code,
            location,
            body,
        }
    }
}

/// Counters tracking captive-portal probe evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PortalStats {
    pub probes_evaluated: u64,
    pub clear_internet_count: u64,
    pub portals_detected: u64,
    pub unsafe_urls_blocked: u64,
    pub inconclusive_count: u64,
}

/// Evaluates HTTP connectivity probes and sanitizes login URLs for Kaleidoscope.
#[derive(Debug, Clone)]
pub struct CaptivePortalDetector {
    probe_url: String,
    last_status: Option<PortalStatus>,
    stats: PortalStats,
}

impl CaptivePortalDetector {
    /// Create a detector using the given connectivity probe URL (which is itself sanitized).
    pub fn new(probe_url: &str) -> Result<Self, UrlSanitizeError> {
        let sanitized = sanitize_login_url(probe_url)?;
        Ok(Self {
            probe_url: sanitized,
            last_status: None,
            stats: PortalStats::default(),
        })
    }

    /// Create a detector using [`DEFAULT_PROBE_URL`].
    pub fn with_default_probe() -> Self {
        Self {
            probe_url: String::from(DEFAULT_PROBE_URL),
            last_status: None,
            stats: PortalStats::default(),
        }
    }

    /// Return the sanitized connectivity probe URL.
    pub fn probe_url(&self) -> &str {
        &self.probe_url
    }

    /// Return the most recent probe evaluation status, if any.
    pub fn last_status(&self) -> Option<&PortalStatus> {
        self.last_status.as_ref()
    }

    /// Return cumulative probe statistics.
    pub const fn stats(&self) -> PortalStats {
        self.stats
    }

    /// Evaluate an HTTP connectivity probe response.
    ///
    /// - `204 No Content` -> [`PortalStatus::ClearInternet`]
    /// - `301 | 302 | 303 | 307 | 308` with `Location` -> sanitized
    ///   [`PortalStatus::CaptivePortalDetected`] or [`PortalStatus::UnsafeLoginUrl`]
    /// - `200 OK` with non-empty body -> sanitized `Location` (if present) or fallback
    ///   `probe_url` in [`PortalStatus::CaptivePortalDetected`]
    /// - All other responses -> [`PortalStatus::ProbeInconclusive`]
    pub fn evaluate(&mut self, response: &ProbeResponse<'_>) -> PortalStatus {
        self.stats.probes_evaluated = self.stats.probes_evaluated.saturating_add(1);

        let status = match response.status_code {
            204 => {
                self.stats.clear_internet_count =
                    self.stats.clear_internet_count.saturating_add(1);
                PortalStatus::ClearInternet
            }
            301 | 302 | 303 | 307 | 308 => match response.location {
                Some(raw_location) => self.classify_login_url(raw_location),
                None => {
                    self.stats.inconclusive_count =
                        self.stats.inconclusive_count.saturating_add(1);
                    PortalStatus::ProbeInconclusive {
                        status_code: response.status_code,
                    }
                }
            },
            200 => {
                if response.body.is_empty() {
                    self.stats.inconclusive_count =
                        self.stats.inconclusive_count.saturating_add(1);
                    PortalStatus::ProbeInconclusive { status_code: 200 }
                } else {
                    let result = match response.location {
                        Some(loc) => sanitize_login_url(loc),
                        None => sanitize_login_url(&self.probe_url),
                    };
                    self.record_sanitized(result)
                }
            }
            other => {
                self.stats.inconclusive_count = self.stats.inconclusive_count.saturating_add(1);
                PortalStatus::ProbeInconclusive { status_code: other }
            }
        };

        self.last_status = Some(status.clone());
        status
    }

    /// Sanitize a raw login URL before handing it to a sandboxed Kaleidoscope tab.
    pub fn sanitize_login_url(raw: &str) -> Result<String, UrlSanitizeError> {
        sanitize_login_url(raw)
    }

    fn classify_login_url(&mut self, raw: &str) -> PortalStatus {
        let result = sanitize_login_url(raw);
        self.record_sanitized(result)
    }

    fn record_sanitized(&mut self, result: Result<String, UrlSanitizeError>) -> PortalStatus {
        match result {
            Ok(login_url) => {
                self.stats.portals_detected = self.stats.portals_detected.saturating_add(1);
                PortalStatus::CaptivePortalDetected { login_url }
            }
            Err(err) => {
                self.stats.unsafe_urls_blocked = self.stats.unsafe_urls_blocked.saturating_add(1);
                PortalStatus::UnsafeLoginUrl(err)
            }
        }
    }
}

/// Strictly validate and normalize a captive-portal login URL.
///
/// Enforces:
/// 1. Non-empty and `<= 1024` bytes.
/// 2. No CR (`\r`), LF (`\n`), or percent-encoded `%0d` / `%0a` CRLF injection.
/// 3. No ASCII control characters (`< 0x20` or `0x7f`), spaces, or non-ASCII bytes.
/// 4. Explicit `http://` or `https://` scheme (case-insensitive, normalized to lowercase).
/// 5. Non-empty host authority without backslashes.
pub fn sanitize_login_url(raw: &str) -> Result<String, UrlSanitizeError> {
    if raw.is_empty() {
        return Err(UrlSanitizeError::Empty);
    }

    let bytes = raw.as_bytes();
    if bytes.len() > MAX_LOGIN_URL_BYTES {
        return Err(UrlSanitizeError::TooLong {
            len: bytes.len(),
            max: MAX_LOGIN_URL_BYTES,
        });
    }

    // Reject raw CRLF, control chars, whitespace, and non-ASCII bytes.
    for &b in bytes {
        if b == b'\r' || b == b'\n' {
            return Err(UrlSanitizeError::CrlfInjection);
        }
        if b <= 0x20 || b >= 0x7f {
            return Err(UrlSanitizeError::ControlOrInvalidChar);
        }
    }

    // Defense-in-depth: reject percent-encoded CR (%0d) and LF (%0a).
    if contains_encoded_crlf(bytes) {
        return Err(UrlSanitizeError::CrlfInjection);
    }

    // Strict scheme check: ONLY http:// or https://.
    let (scheme_norm, rest) = if starts_with_ignore_ascii_case(raw, "https://") {
        ("https://", &raw[8..])
    } else if starts_with_ignore_ascii_case(raw, "http://") {
        ("http://", &raw[7..])
    } else {
        return Err(UrlSanitizeError::DisallowedScheme);
    };

    // Extract authority (everything before '/', '?', or '#').
    let authority_end = rest
        .bytes()
        .position(|b| b == b'/' || b == b'?' || b == b'#')
        .unwrap_or(rest.len());
    let authority = &rest[..authority_end];

    if authority.is_empty() {
        return Err(UrlSanitizeError::MissingHost);
    }

    // Reject backslashes in authority to prevent browser/parser host confusion.
    if authority.as_bytes().contains(&b'\\') {
        return Err(UrlSanitizeError::InvalidAuthority);
    }

    // Reject empty host before port (e.g. "http://:8080/login").
    let host_part = if authority.starts_with('[') {
        // Bracketed IPv6 literal must contain closing ']'.
        match authority.find(']') {
            Some(idx) if idx > 1 => &authority[..=idx],
            _ => return Err(UrlSanitizeError::InvalidAuthority),
        }
    } else {
        match authority.find(':') {
            Some(colon) => &authority[..colon],
            None => authority,
        }
    };

    if host_part.is_empty() {
        return Err(UrlSanitizeError::MissingHost);
    }

    let mut normalized = String::with_capacity(scheme_norm.len() + rest.len());
    normalized.push_str(scheme_norm);
    normalized.push_str(rest);
    Ok(normalized)
}

fn starts_with_ignore_ascii_case(haystack: &str, prefix: &str) -> bool {
    let hb = haystack.as_bytes();
    let pb = prefix.as_bytes();
    if hb.len() < pb.len() {
        return false;
    }
    for i in 0..pb.len() {
        if hb[i].to_ascii_lowercase() != pb[i].to_ascii_lowercase() {
            return false;
        }
    }
    true
}

fn contains_encoded_crlf(bytes: &[u8]) -> bool {
    if bytes.len() < 3 {
        return false;
    }
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'%' && bytes[i + 1] == b'0' {
            let third = bytes[i + 2].to_ascii_lowercase();
            if third == b'a' || third == b'd' {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_204_reports_clear_internet() {
        let mut detector = CaptivePortalDetector::with_default_probe();
        let resp = ProbeResponse::new(204, None, b"");
        let status = detector.evaluate(&resp);
        assert_eq!(status, PortalStatus::ClearInternet);
        assert_eq!(detector.last_status(), Some(&PortalStatus::ClearInternet));
        assert_eq!(detector.stats().clear_internet_count, 1);
        assert_eq!(detector.stats().portals_detected, 0);
    }

    #[test]
    fn probe_redirects_detect_captive_portal_with_sanitized_url() {
        let mut detector = CaptivePortalDetector::with_default_probe();
        for code in [301u16, 302, 303, 307, 308] {
            let resp = ProbeResponse::new(
                code,
                Some("HTTPS://portal.airport.example/login?session=abc123"),
                b"",
            );
            let status = detector.evaluate(&resp);
            assert_eq!(
                status,
                PortalStatus::CaptivePortalDetected {
                    login_url: String::from("https://portal.airport.example/login?session=abc123"),
                }
            );
        }
        assert_eq!(detector.stats().portals_detected, 5);
    }

    #[test]
    fn probe_200_with_body_detects_portal_and_falls_back_to_probe_url() {
        let mut detector =
            CaptivePortalDetector::new("http://connectivity.sexos.org/generate_204").unwrap();
        let resp = ProbeResponse::new(200, None, b"<html><body>Sign in to Hotel WiFi</body></html>");
        let status = detector.evaluate(&resp);
        assert_eq!(
            status,
            PortalStatus::CaptivePortalDetected {
                login_url: String::from("http://connectivity.sexos.org/generate_204"),
            }
        );

        // 200 OK with empty body is inconclusive, not a captive portal.
        let empty_200 = ProbeResponse::new(200, None, b"");
        assert_eq!(
            detector.evaluate(&empty_200),
            PortalStatus::ProbeInconclusive { status_code: 200 }
        );
    }

    #[test]
    fn rejects_disallowed_schemes_javascript_file_data() {
        let mut detector = CaptivePortalDetector::with_default_probe();
        let hostile_urls = [
            "javascript:alert(document.cookie)",
            "JAVASCRIPT:fetch('http://evil')",
            "file:///etc/passwd",
            "data:text/html,<script>alert(1)</script>",
            "ftp://portal.example/login",
            "//protocol-relative.example/login",
        ];

        for url in hostile_urls {
            let resp = ProbeResponse::new(302, Some(url), b"");
            assert_eq!(
                detector.evaluate(&resp),
                PortalStatus::UnsafeLoginUrl(UrlSanitizeError::DisallowedScheme)
            );
        }
        assert_eq!(detector.stats().unsafe_urls_blocked, hostile_urls.len() as u64);
        assert_eq!(detector.stats().portals_detected, 0);
    }

    #[test]
    fn rejects_crlf_and_control_char_injection() {
        let mut detector = CaptivePortalDetector::with_default_probe();

        let crlf = ProbeResponse::new(
            302,
            Some("https://portal.example/login\r\nSet-Cookie: admin=1"),
            b"",
        );
        assert_eq!(
            detector.evaluate(&crlf),
            PortalStatus::UnsafeLoginUrl(UrlSanitizeError::CrlfInjection)
        );

        let encoded_crlf = ProbeResponse::new(
            302,
            Some("https://portal.example/login%0d%0aX-Injected:1"),
            b"",
        );
        assert_eq!(
            detector.evaluate(&encoded_crlf),
            PortalStatus::UnsafeLoginUrl(UrlSanitizeError::CrlfInjection)
        );

        let nul_byte = ProbeResponse::new(302, Some("https://portal.example/lo\0gin"), b"");
        assert_eq!(
            detector.evaluate(&nul_byte),
            PortalStatus::UnsafeLoginUrl(UrlSanitizeError::ControlOrInvalidChar)
        );
    }

    #[test]
    fn rejects_oversized_url_over_1024_bytes() {
        // Exactly 1024 bytes is accepted.
        let prefix = "https://portal.example/";
        let mut exact = String::from(prefix);
        while exact.len() < MAX_LOGIN_URL_BYTES {
            exact.push('a');
        }
        assert_eq!(exact.len(), MAX_LOGIN_URL_BYTES);
        assert!(sanitize_login_url(&exact).is_ok());

        // 1025 bytes is rejected.
        let mut too_long = exact;
        too_long.push('b');
        assert_eq!(
            sanitize_login_url(&too_long),
            Err(UrlSanitizeError::TooLong {
                len: 1025,
                max: MAX_LOGIN_URL_BYTES,
            })
        );
    }

    #[test]
    fn rejects_missing_host_and_backslash_authority() {
        assert_eq!(sanitize_login_url(""), Err(UrlSanitizeError::Empty));
        assert_eq!(
            sanitize_login_url("https://"),
            Err(UrlSanitizeError::MissingHost)
        );
        assert_eq!(
            sanitize_login_url("http:///login"),
            Err(UrlSanitizeError::MissingHost)
        );
        assert_eq!(
            sanitize_login_url("https://evil.example\\@good.example/"),
            Err(UrlSanitizeError::InvalidAuthority)
        );
        // Valid IPv6 host literal is permitted.
        assert!(sanitize_login_url("https://[fd00::1]:8443/portal").is_ok());
    }
}
