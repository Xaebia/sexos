// SPDX-License-Identifier: GPL-3.0-only
//! Strict OpenSSH `known_hosts` parsing and fail-closed host-key verification (`#![no_std]` + `alloc`).
//!
//! Supports:
//! - Standard OpenSSH lines (`host[,alias] algorithm base64-blob [comment]`)
//! - Non-default ports (`[host]:port`)
//! - `@revoked` markers (always checked before trusting any key)
//! - Legacy SexOS `SHA256:...` fingerprint entries for backward compatibility
//! - Fail-closed handling on key mismatch, algorithm downgrade, revoked key,
//!   malformed entry for the queried host, and unknown host under [`StrictHostKeyMode::Strict`].

use crate::keys::{base64, fingerprint, unbase64};
use crate::wire::Reader;
use alloc::format;
use alloc::string::{String, ToString};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrictHostKeyMode {
    /// Reject unknown hosts as well as mismatches, revocations, and malformed entries.
    Strict,
    /// Accept and return a canonical OpenSSH entry for unknown hosts, while still
    /// failing closed on mismatches, revocations, algorithm downgrades, and malformed entries.
    AcceptNew,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostKeyCheck {
    Trusted,
    AcceptedNew { entry: String },
    Mismatch {
        host: String,
        expected_alg: String,
        expected_fingerprint: String,
        presented_alg: String,
        presented_fingerprint: String,
    },
    Revoked {
        host: String,
        fingerprint: String,
    },
    Unknown {
        host: String,
        algorithm: String,
        fingerprint: String,
    },
    Malformed {
        host: String,
        line: usize,
    },
}

impl HostKeyCheck {
    pub fn is_allowed(&self) -> bool {
        matches!(self, HostKeyCheck::Trusted | HostKeyCheck::AcceptedNew { .. })
    }
}

/// Canonical `known_hosts` host token (`host` for port 22, `[host]:port` otherwise).
pub fn format_host_name(host: &str, port: u16) -> String {
    let lower = host.trim().to_ascii_lowercase();
    if port == 22 {
        lower
    } else {
        format!("[{lower}]:{port}")
    }
}

/// Formats a canonical OpenSSH `known_hosts` line for persisting a newly accepted host key.
pub fn format_openssh_entry(host: &str, port: u16, algorithm: &str, blob: &[u8]) -> String {
    format!("{} {} {}", format_host_name(host, port), algorithm, base64(blob))
}

fn glob_match_ci(pattern: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_t = 0usize;
    while ti < text.len() {
        if pi < pattern.len()
            && (pattern[pi] == b'?' || pattern[pi].eq_ignore_ascii_case(&text[ti]))
        {
            pi += 1;
            ti += 1;
        } else if pi < pattern.len() && pattern[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == b'*' {
        pi += 1;
    }
    pi == pattern.len()
}

fn pattern_matches(pattern: &str, target: &str) -> bool {
    let p = pattern.trim();
    if p.is_empty() || p.starts_with('!') {
        return false;
    }
    glob_match_ci(p.as_bytes(), target.as_bytes())
}

fn host_field_matches(field: &str, target: &str) -> bool {
    // Exclude negated host tokens (`!bad.example`), while supporting `*` and `?` wildcards.
    let mut matched = false;
    for tok in field.split(',') {
        let t = tok.trim();
        if let Some(neg) = t.strip_prefix('!') {
            if glob_match_ci(neg.as_bytes(), target.as_bytes()) {
                return false;
            }
        } else if pattern_matches(t, target) {
            matched = true;
        }
    }
    matched
}

fn validate_blob(algorithm: &str, blob: &[u8]) -> bool {
    let mut r = Reader::new(blob);
    let Ok(kt) = r.string() else { return false };
    match algorithm {
        "ssh-ed25519" => {
            kt == b"ssh-ed25519"
                && r.string().is_ok_and(|pk| pk.len() == 32)
                && r.rest().is_empty()
        }
        "ecdsa-sha2-nistp256" => {
            kt == b"ecdsa-sha2-nistp256"
                && r.string().is_ok_and(|c| c == b"nistp256")
                && r.string().is_ok_and(|pt| !pt.is_empty())
                && r.rest().is_empty()
        }
        "rsa-sha2-256" | "rsa-sha2-512" => {
            kt == b"ssh-rsa"
                && r.mpint().is_ok()
                && r.mpint().is_ok()
                && r.rest().is_empty()
        }
        _ => false,
    }
}

/// Checks a presented host key against `known_hosts_text`.
///
/// Security invariants:
/// - Always fails closed if the presented key blob doesn't match `algorithm` or is truncated.
/// - `@revoked` entries take precedence over any matching trust entry.
/// - If any line matches `host` (at `port`), only an exact matching key (same algorithm AND
///   identical blob or legacy SHA-256 fingerprint) is `Trusted`; algorithm changes/downgrades
///   or different keys fail closed as `Mismatch`.
/// - Under [`StrictHostKeyMode::Strict`], unknown hosts fail closed as `Unknown`.
pub fn check_host_key(
    known_hosts_text: &str,
    host: &str,
    port: u16,
    algorithm: &str,
    blob: &[u8],
    mode: StrictHostKeyMode,
) -> HostKeyCheck {
    let target = format_host_name(host, port);
    let presented_fp = fingerprint(blob);

    if !validate_blob(algorithm, blob) {
        return HostKeyCheck::Malformed { host: target, line: 0 };
    }

    let mut trusted = false;
    let mut first_mismatch: Option<(String, String)> = None;
    let mut malformed_line: Option<usize> = None;

    for (idx, raw) in known_hosts_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else { continue };

        let (revoked, host_field) = if first == "@revoked" {
            let Some(h) = parts.next() else { continue };
            (true, h)
        } else if first.starts_with('@') {
            // Other OpenSSH markers (e.g. @cert-authority) are not supported; skip if unrelated.
            if let Some(h) = parts.next() {
                if host_field_matches(h, &target) {
                    malformed_line.get_or_insert(idx + 1);
                }
            }
            continue;
        } else {
            (false, first)
        };

        if !host_field_matches(host_field, &target) {
            continue;
        }

        let (Some(entry_alg), Some(entry_key)) = (parts.next(), parts.next()) else {
            if revoked {
                return HostKeyCheck::Malformed { host: target, line: idx + 1 };
            }
            malformed_line.get_or_insert(idx + 1);
            continue;
        };

        // Match either canonical OpenSSH base64 key blob OR legacy SexOS `SHA256:...` fingerprint.
        let (entry_fp, key_exact) = if entry_key.starts_with("SHA256:") {
            let norm = entry_key.trim_end_matches('=');
            (norm.to_string(), entry_alg == algorithm && norm == presented_fp)
        } else {
            let Some(entry_blob) = unbase64(entry_key) else {
                if revoked {
                    return HostKeyCheck::Malformed { host: target, line: idx + 1 };
                }
                malformed_line.get_or_insert(idx + 1);
                continue;
            };
            if !validate_blob(entry_alg, &entry_blob) {
                if revoked {
                    return HostKeyCheck::Malformed { host: target, line: idx + 1 };
                }
                malformed_line.get_or_insert(idx + 1);
                continue;
            }
            let fp = fingerprint(&entry_blob);
            (fp, entry_alg == algorithm && entry_blob == blob)
        };

        if revoked {
            if key_exact || entry_fp == presented_fp {
                return HostKeyCheck::Revoked { host: target, fingerprint: presented_fp };
            }
            continue;
        }

        if key_exact {
            trusted = true;
        } else if first_mismatch.is_none() {
            first_mismatch = Some((entry_alg.to_string(), entry_fp));
        }
    }

    // Fail closed if ANY matching line (including a malformed entry alongside a valid one) is corrupt.
    if let Some(line) = malformed_line {
        return HostKeyCheck::Malformed { host: target, line };
    }
    if trusted {
        return HostKeyCheck::Trusted;
    }
    if let Some((expected_alg, expected_fingerprint)) = first_mismatch {
        return HostKeyCheck::Mismatch {
            host: target,
            expected_alg,
            expected_fingerprint,
            presented_alg: algorithm.to_string(),
            presented_fingerprint: presented_fp,
        };
    }
    match mode {
        StrictHostKeyMode::Strict => HostKeyCheck::Unknown {
            host: target,
            algorithm: algorithm.to_string(),
            fingerprint: presented_fp,
        },
        StrictHostKeyMode::AcceptNew => HostKeyCheck::AcceptedNew {
            entry: format_openssh_entry(host, port, algorithm, blob),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::Ed25519;

    #[test]
    fn strict_and_accept_new_host_key_checks_fail_closed() {
        let host_a = Ed25519::from_seed([11; 32]);
        let host_b = Ed25519::from_seed([22; 32]);
        let blob_a = host_a.public_blob();
        let blob_b = host_b.public_blob();
        let fp_a = fingerprint(&blob_a);
        let fp_b = fingerprint(&blob_b);

        // Unknown host: Strict refuses, AcceptNew emits canonical OpenSSH line.
        assert_eq!(
            check_host_key("", "x17.local", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Unknown {
                host: "x17.local".into(),
                algorithm: "ssh-ed25519".into(),
                fingerprint: fp_a.clone(),
            }
        );
        let accepted = check_host_key("", "x17.local", 2222, "ssh-ed25519", &blob_a, StrictHostKeyMode::AcceptNew);
        let HostKeyCheck::AcceptedNew { entry } = accepted else { panic!("expected AcceptedNew") };
        assert!(entry.starts_with("[x17.local]:2222 ssh-ed25519 "));

        // Case-insensitive & comma-separated hosts match cleanly.
        let known = format!("github.com,140.82.121.4 ssh-ed25519 {}\n", base64(&blob_a));
        assert_eq!(
            check_host_key(&known, "GitHub.COM", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Trusted
        );

        // Changed ssh-ed25519 key fails closed even under AcceptNew.
        assert_eq!(
            check_host_key(&known, "github.com", 22, "ssh-ed25519", &blob_b, StrictHostKeyMode::AcceptNew),
            HostKeyCheck::Mismatch {
                host: "github.com".into(),
                expected_alg: "ssh-ed25519".into(),
                expected_fingerprint: fp_a.clone(),
                presented_alg: "ssh-ed25519".into(),
                presented_fingerprint: fp_b.clone(),
            }
        );

        // @revoked overrides a trusted entry for the same host and key.
        let revoked = format!("{known}@revoked github.com ssh-ed25519 {}\n", base64(&blob_a));
        assert_eq!(
            check_host_key(&revoked, "github.com", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::AcceptNew),
            HostKeyCheck::Revoked { host: "github.com".into(), fingerprint: fp_a.clone() }
        );

        // Legacy SexOS SHA256:... line still verifies and rejects mismatches.
        let legacy = format!("x17.local ssh-ed25519 {fp_a}\n");
        assert_eq!(
            check_host_key(&legacy, "x17.local", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Trusted
        );
        assert!(matches!(
            check_host_key(&legacy, "x17.local", 22, "ssh-ed25519", &blob_b, StrictHostKeyMode::AcceptNew),
            HostKeyCheck::Mismatch { .. }
        ));

        // Malformed line matching the queried host fails closed.
        let bad = "x17.local ssh-ed25519 not-valid-key\n";
        assert!(matches!(
            check_host_key(bad, "x17.local", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::AcceptNew),
            HostKeyCheck::Malformed { line: 1, .. }
        ));

        // Truncated/corrupt presented blob fails closed.
        assert!(matches!(
            check_host_key("", "x17.local", 22, "ssh-ed25519", b"short", StrictHostKeyMode::AcceptNew),
            HostKeyCheck::Malformed { line: 0, .. }
        ));

        // OpenSSH wildcard revocation (`@revoked * ...`) overrides trusted entries.
        let wildcard_revoked = format!("{known}@revoked * ssh-ed25519 {}\n", base64(&blob_a));
        assert_eq!(
            check_host_key(&wildcard_revoked, "github.com", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Revoked { host: "github.com".into(), fingerprint: fp_a.clone() }
        );

        // Malformed matching @revoked line fails closed even alongside a valid trusted line.
        let corrupt_revoked = format!("{known}@revoked *.com ssh-ed25519 bad=garbage\n");
        assert!(matches!(
            check_host_key(&corrupt_revoked, "github.com", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Malformed { line: 2, .. }
        ));

        // Base64 garbage after '=' padding is rejected.
        let pad_garbage = format!("x17.local ssh-ed25519 {}=evil\n", base64(&blob_a).trim_end_matches('='));
        assert!(matches!(
            check_host_key(&pad_garbage, "x17.local", 22, "ssh-ed25519", &blob_a, StrictHostKeyMode::Strict),
            HostKeyCheck::Malformed { line: 1, .. }
        ));
    }
}
