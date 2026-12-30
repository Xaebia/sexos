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

use crate::keys::{base64, fingerprint, fingerprint_from_digest, unbase64_into};
use crate::wire::Reader;
use alloc::borrow::Cow;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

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

/// SWAR 8-byte-at-a-time search for `needle` in `haystack`.
#[inline]
fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let mut i = 0usize;
    let len = haystack.len();
    let mask = u64::from_ne_bytes([needle; 8]);
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    while i + 8 <= len {
        let word = u64::from_ne_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let x = word ^ mask;
        let has_zero = x.wrapping_sub(LO) & !x & HI;
        if has_zero != 0 {
            #[cfg(target_endian = "little")]
            let offset = (has_zero.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let offset = (has_zero.leading_zeros() >> 3) as usize;
            return Some(i + offset);
        }
        i += 8;
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Matches a whitespace-free ASCII host-field (`host[,alias,!neg,...]`) against lowercase `target`.
#[inline]
fn host_field_matches_ascii(field: &[u8], target: &[u8]) -> bool {
    let mut matched = false;
    let mut pos = 0usize;
    let len = field.len();
    let t0 = target.first().copied();
    while pos < len {
        let end = match find_byte(&field[pos..], b',') {
            Some(off) => pos + off,
            None => len,
        };
        let tok = &field[pos..end];
        pos = end + 1;
        if tok.is_empty() {
            continue;
        }
        let first = tok[0];
        if first == b'!' {
            let neg = &tok[1..];
            if !neg.is_empty() {
                let n0 = neg[0];
                if n0 == b'*' || n0 == b'?' || t0.is_some_and(|tb| n0.eq_ignore_ascii_case(&tb)) {
                    if glob_match_ci(neg, target) {
                        return false;
                    }
                }
            }
        } else if !matched {
            if first == b'*'
                || first == b'?'
                || t0.is_some_and(|tb| first.eq_ignore_ascii_case(&tb))
            {
                if glob_match_ci(tok, target) {
                    matched = true;
                }
            }
        }
    }
    matched
}

fn host_field_matches(field: &str, ascii_token: bool, target: &[u8]) -> bool {
    if ascii_token {
        return host_field_matches_ascii(field.as_bytes(), target);
    }
    // Exclude negated host tokens (`!bad.example`), while supporting `*` and `?` wildcards.
    let mut matched = false;
    for tok in field.split(',') {
        let t = tok.trim();
        if let Some(neg) = t.strip_prefix('!') {
            if glob_match_ci(neg.as_bytes(), target) {
                return false;
            }
        } else if !t.is_empty() && glob_match_ci(t.as_bytes(), target) {
            matched = true;
        }
    }
    matched
}

/// Fast SWAR ASCII token splitter for `known_hosts` lines.
/// Returns `Some((token, is_ascii_token, rest))`.
/// Falls back to Unicode `str::trim_start`/`split_whitespace` if any non-ASCII byte appears
/// before the end of the token.
#[inline]
fn split_next_token(raw: &str) -> Option<(&str, bool, &str)> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= len {
        return None;
    }
    if bytes[i] >= 0x80 {
        let trimmed = raw.trim_start();
        let first = trimmed.split_whitespace().next()?;
        let rest = &trimmed[first.len()..];
        return Some((first, false, rest));
    }
    let start = i;
    // Fast 8-byte SWAR scan: advance 8 bytes at a time while all bytes are printable
    // ASCII (> 0x20 and < 0x80), guaranteeing neither whitespace nor non-ASCII UTF-8.
    const HI: u64 = 0x8080_8080_8080_8080;
    const THRESH: u64 = 0x2121_2121_2121_2121; // byte <= 0x20 triggers borrow on `word - 0x21`
    while i + 8 <= len {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        // Any byte >= 0x80 sets a bit in `word & HI`; any byte <= 0x20 sets the high bit
        // of `(word.wrapping_sub(THRESH) & !word & HI)` (since `word & HI == 0` is checked).
        let special = (word & HI) | (word.wrapping_sub(THRESH) & !word & HI);
        if special != 0 {
            break;
        }
        i += 8;
    }
    while i < len && !bytes[i].is_ascii_whitespace() {
        if bytes[i] >= 0x80 {
            let trimmed = raw.trim_start();
            let first = trimmed.split_whitespace().next()?;
            let rest = &trimmed[first.len()..];
            return Some((first, false, rest));
        }
        i += 1;
    }
    Some((&raw[start..i], true, &raw[i..]))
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
    let trimmed_host = host.trim();
    let target: Cow<'_, str> = if port == 22 && !trimmed_host.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Borrowed(trimmed_host)
    } else {
        Cow::Owned(format_host_name(host, port))
    };

    if !validate_blob(algorithm, blob) {
        return HostKeyCheck::Malformed {
            host: target.into_owned(),
            line: 0,
        };
    }

    let target_bytes = target.as_bytes();
    let mut presented_digest: Option<[u8; 32]> = None;
    let mut presented_fp: Option<String> = None;
    let mut entry_blob = Vec::new();

    let mut trusted = false;
    let mut first_mismatch: Option<(String, String)> = None;
    let mut malformed_line: Option<usize> = None;

    let text_bytes = known_hosts_text.as_bytes();
    let mut cursor = 0usize;
    let mut idx = 0usize;
    while cursor < text_bytes.len() {
        let line_end = match find_byte(&text_bytes[cursor..], b'\n') {
            Some(off) => cursor + off,
            None => text_bytes.len(),
        };
        let raw_end = if line_end > cursor && text_bytes[line_end - 1] == b'\r' {
            line_end - 1
        } else {
            line_end
        };
        let raw = &known_hosts_text[cursor..raw_end];
        cursor = if line_end < text_bytes.len() {
            line_end + 1
        } else {
            text_bytes.len()
        };
        let line_num = idx + 1;
        idx += 1;

        let Some((first, first_ascii, after_first)) = split_next_token(raw) else {
            continue;
        };
        if first.starts_with('#') {
            continue;
        }

        let (revoked, host_field, host_ascii, after_host) = if first == "@revoked" {
            let Some((h, h_ascii, rest)) = split_next_token(after_first) else {
                continue;
            };
            (true, h, h_ascii, rest)
        } else if first.starts_with('@') {
            // Other OpenSSH markers (e.g. @cert-authority) are not supported; skip if unrelated.
            if let Some((h, h_ascii, _)) = split_next_token(after_first) {
                if host_field_matches(h, h_ascii, target_bytes) {
                    malformed_line.get_or_insert(line_num);
                }
            }
            continue;
        } else {
            (false, first, first_ascii, after_first)
        };

        if !host_field_matches(host_field, host_ascii, target_bytes) {
            continue;
        }

        let mut parts = after_host.split_whitespace();
        let (Some(entry_alg), Some(entry_key)) = (parts.next(), parts.next()) else {
            if revoked {
                return HostKeyCheck::Malformed {
                    host: target.into_owned(),
                    line: line_num,
                };
            }
            malformed_line.get_or_insert(line_num);
            continue;
        };

        // Match either canonical OpenSSH base64 key blob OR legacy SexOS `SHA256:...` fingerprint.
        if entry_key.starts_with("SHA256:") {
            let norm = entry_key.trim_end_matches('=');
            let pfp = presented_fp.get_or_insert_with(|| {
                let d = *presented_digest.get_or_insert_with(|| Sha256::digest(blob).into());
                fingerprint_from_digest(&d)
            });
            let fp_matches = norm == pfp.as_str();
            let key_exact = entry_alg == algorithm && fp_matches;
            if revoked {
                if fp_matches {
                    return HostKeyCheck::Revoked {
                        host: target.into_owned(),
                        fingerprint: presented_fp.unwrap(),
                    };
                }
                continue;
            }
            if key_exact {
                trusted = true;
            } else if first_mismatch.is_none() {
                first_mismatch = Some((entry_alg.to_string(), norm.to_string()));
            }
        } else {
            if unbase64_into(entry_key, &mut entry_blob).is_none()
                || !validate_blob(entry_alg, &entry_blob)
            {
                if revoked {
                    return HostKeyCheck::Malformed {
                        host: target.into_owned(),
                        line: line_num,
                    };
                }
                malformed_line.get_or_insert(line_num);
                continue;
            }

            let blob_matches = entry_blob.as_slice() == blob;
            if revoked {
                let is_revoked = if blob_matches {
                    true
                } else {
                    let pd = *presented_digest.get_or_insert_with(|| Sha256::digest(blob).into());
                    let ed: [u8; 32] = Sha256::digest(&entry_blob).into();
                    ed == pd
                };
                if is_revoked {
                    let pfp = presented_fp.unwrap_or_else(|| {
                        let d = *presented_digest.get_or_insert_with(|| Sha256::digest(blob).into());
                        fingerprint_from_digest(&d)
                    });
                    return HostKeyCheck::Revoked {
                        host: target.into_owned(),
                        fingerprint: pfp,
                    };
                }
                continue;
            }

            if entry_alg == algorithm && blob_matches {
                trusted = true;
            } else if first_mismatch.is_none() {
                first_mismatch = Some((entry_alg.to_string(), fingerprint(&entry_blob)));
            }
        }
    }

    // Fail closed if ANY matching line (including a malformed entry alongside a valid one) is corrupt.
    if let Some(line) = malformed_line {
        return HostKeyCheck::Malformed {
            host: target.into_owned(),
            line,
        };
    }
    if trusted {
        return HostKeyCheck::Trusted;
    }
    if let Some((expected_alg, expected_fingerprint)) = first_mismatch {
        let pfp = presented_fp.unwrap_or_else(|| {
            let d = *presented_digest.get_or_insert_with(|| Sha256::digest(blob).into());
            fingerprint_from_digest(&d)
        });
        return HostKeyCheck::Mismatch {
            host: target.into_owned(),
            expected_alg,
            expected_fingerprint,
            presented_alg: algorithm.to_string(),
            presented_fingerprint: pfp,
        };
    }
    match mode {
        StrictHostKeyMode::Strict => {
            let pfp = presented_fp.unwrap_or_else(|| {
                let d = *presented_digest.get_or_insert_with(|| Sha256::digest(blob).into());
                fingerprint_from_digest(&d)
            });
            HostKeyCheck::Unknown {
                host: target.into_owned(),
                algorithm: algorithm.to_string(),
                fingerprint: pfp,
            }
        }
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
