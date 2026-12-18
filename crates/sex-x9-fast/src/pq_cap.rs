// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` PQ-hybrid (`Ed25519 + ML-DSA-87`) `cap://` / `xp://` capability URI
//! signer and verifier using `sex-crypt::hybrid` (`b"x9.cap.token.v2"`).
//!
//! Enforces:
//! - `cap://` and `xp://` schemes
//! - Canonical `path_prefix` (rejecting `..`, `\0`, traversal, and empty/malformed paths)
//! - `?ops=` (`r`, `w`, `c`, `d`, `x`, `i`, or valid service action names)
//! - Optional `&exp=` Unix seconds expiry
//! - Optional `&pku=` hardware PKU domain (`1..=15`, rejecting `0` or `> 15`)
//! - Mandatory `&hsig=<hex>` dual `Ed25519 + ML-DSA-87` verification when
//!   `require_hybrid_signed = true` (rejecting unsigned, classical-only, PQ-only,
//!   or forged signatures) across all organ services (`sexfiles`, `beau-5090/zebra`,
//!   `zimacube/vault`, `local/sys/*`, `tether/screen`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;
use sex_crypt::hybrid::{
    HybridError, HybridSignKey, HybridSignature, HybridVerifyKey, HYBRID_SIG_LEN,
};

/// Domain separator bound into dual-mandatory `Ed25519 + ML-DSA-87` `cap://` / `xp://` signatures.
pub const CAP_TOKEN_DOMAIN: &[u8] = b"x9.cap.token.v2";

/// Recognized URI scheme for capability tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapUriScheme {
    Cap,
    Xp,
}

impl CapUriScheme {
    pub const fn as_prefix(self) -> &'static str {
        match self {
            Self::Cap => "cap://",
            Self::Xp => "xp://",
        }
    }
}

/// Recognized SexOS / X9 organ service classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrganService {
    Sexfiles,
    Beau5090Zebra,
    ZimacubeVault,
    LocalSys,
    TetherScreen,
    Other,
}

/// Errors produced while parsing, signing, or verifying PQ-hybrid capability URIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqCapErr {
    InvalidScheme,
    MissingAuthority,
    InvalidPath,
    PathEscape,
    MissingOps,
    InvalidOps,
    DuplicateQueryField,
    UnknownQueryField,
    InvalidExpiry,
    InvalidPkuDomain,
    MissingHybridSignature,
    InvalidSignatureHex,
    InvalidSignature,
    Expired,
    PkuMismatch { expected: u8, got: u8 },
    AlreadySigned,
    Crypto(HybridError),
}

impl From<HybridError> for PqCapErr {
    #[inline]
    fn from(err: HybridError) -> Self {
        Self::Crypto(err)
    }
}

/// Parsed and verified capability URI token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCapUri {
    pub scheme: CapUriScheme,
    pub organ: OrganService,
    pub authority: String,
    pub canonical_path: String,
    pub ops: String,
    pub expires_at: Option<u64>,
    pub pku_domain: Option<u8>,
    pub hybrid_signed: bool,
}

impl VerifiedCapUri {
    /// Returns `true` if `target_path` (which must be canonical and free of `..`),
    /// `op`, `now_secs`, and optional `caller_pku` are authorized by this token.
    pub fn allows(
        &self,
        target_authority: &str,
        target_path: &str,
        op: &str,
        now_secs: u64,
        caller_pku: Option<u8>,
    ) -> bool {
        if self.authority != target_authority {
            return false;
        }
        if let Some(exp) = self.expires_at {
            if now_secs > exp {
                return false;
            }
        }
        if let (Some(bound_pku), Some(caller)) = (self.pku_domain, caller_pku) {
            if bound_pku != caller {
                return false;
            }
        }
        let Some(clean_target) = canonicalize_cap_path(target_path) else {
            return false;
        };
        if !path_within_prefix(&clean_target, &self.canonical_path) {
            return false;
        }
        ops_allows(self.organ, &self.ops, op)
    }
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn validate_percent_escapes(s: &str) -> Result<(), PqCapErr> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(PqCapErr::InvalidPath);
            }
            let hi = decode_hex_nibble(bytes[i + 1]).ok_or(PqCapErr::InvalidPath)?;
            let lo = decode_hex_nibble(bytes[i + 2]).ok_or(PqCapErr::InvalidPath)?;
            let decoded = (hi << 4) | lo;
            if matches!(decoded, b'.' | b'/' | b'\\' | b'%') {
                return Err(PqCapErr::PathEscape);
            }
            if decoded < 0x21 || decoded > 0x7E || matches!(decoded, b'?' | b'#' | b'&') {
                return Err(PqCapErr::InvalidPath);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    Ok(())
}

/// Canonicalizes a capability path: absolute (`/...`), rejects `\0`, control bytes,
/// whitespace, backslashes, consecutive slashes (`//`), percent-encoded traversal or
/// separators (`%2e`, `%2f`, `%5c`, invalid `%`), and `..` traversal segments.
pub fn canonicalize_cap_path(path: &str) -> Option<String> {
    if path.contains('\0')
        || path.contains('\\')
        || path.contains("//")
        || path.bytes().any(|b| b < 0x21 || b > 0x7E)
        || validate_percent_escapes(path).is_err()
    {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => return None,
            s => parts.push(s),
        }
    }
    let mut out = String::with_capacity(path.len() + 1);
    out.push('/');
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(part);
    }
    Some(out)
}

/// Returns `true` iff `path` is equal to `prefix` or strictly beneath `prefix` on a `/` boundary.
#[inline]
pub fn path_within_prefix(path: &str, prefix: &str) -> bool {
    if prefix == "/" {
        return path.starts_with('/');
    }
    path == prefix
        || (path.starts_with(prefix) && path.as_bytes().get(prefix.len()) == Some(&b'/'))
}

fn classify_organ(authority: &str, canonical_path: &str) -> OrganService {
    if authority == "sexfiles" {
        OrganService::Sexfiles
    } else if authority == "beau-5090"
        && path_within_prefix(canonical_path, "/zebra")
    {
        OrganService::Beau5090Zebra
    } else if authority == "zimacube"
        && path_within_prefix(canonical_path, "/vault")
    {
        OrganService::ZimacubeVault
    } else if authority == "local"
        && path_within_prefix(canonical_path, "/sys")
    {
        OrganService::LocalSys
    } else if authority == "tether"
        && path_within_prefix(canonical_path, "/screen")
    {
        OrganService::TetherScreen
    } else {
        OrganService::Other
    }
}

fn is_compact_flag_byte(b: u8) -> bool {
    matches!(b, b'r' | b'w' | b'c' | b'd' | b'x' | b'i')
}

fn is_compact_flag_token(token: &str) -> bool {
    if token.is_empty() || token.len() > 6 {
        return false;
    }
    let mut mask = 0u8;
    for b in token.bytes() {
        let bit = match b {
            b'r' => 1 << 0,
            b'w' => 1 << 1,
            b'c' => 1 << 2,
            b'd' => 1 << 3,
            b'x' => 1 << 4,
            b'i' => 1 << 5,
            _ => return false,
        };
        if (mask & bit) != 0 {
            return false;
        }
        mask |= bit;
    }
    true
}

fn valid_ops_str(organ: OrganService, v: &str) -> bool {
    if v.is_empty() {
        return false;
    }
    if organ == OrganService::Sexfiles {
        return is_compact_flag_token(v);
    }
    v.split(',').all(|tok| {
        !tok.is_empty()
            && tok
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    })
}

fn ops_allows(organ: OrganService, granted: &str, needed: &str) -> bool {
    if granted.is_empty() || needed.is_empty() {
        return false;
    }
    for token in granted.split(',') {
        if token == needed {
            return true;
        }
        if needed.len() == 1 {
            let ch = needed.as_bytes()[0];
            let compact_allowed = if organ == OrganService::Sexfiles {
                is_compact_flag_token(token)
            } else {
                is_compact_flag_token(token)
            };
            if is_compact_flag_byte(ch) && compact_allowed && token.as_bytes().contains(&ch) {
                return true;
            }
        }
    }
    false
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.is_empty() || s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in s.as_bytes().chunks_exact(2) {
        let nib = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        };
        out.push((nib(pair[0])? << 4) | nib(pair[1])?);
    }
    Some(out)
}

/// Dual-signs an unsigned `cap://` or `xp://` token with `Ed25519 + ML-DSA-87`
/// (`b"x9.cap.token.v2"`), returning `<unsigned_uri>&hsig=<hex>`.
pub fn sign_hybrid_cap_uri(unsigned_uri: &str, sk: &HybridSignKey) -> Result<String, PqCapErr> {
    if unsigned_uri.contains("&hsig=") || unsigned_uri.contains("?hsig=") {
        return Err(PqCapErr::AlreadySigned);
    }
    // Validate syntax and canonical path before signing.
    verify_hybrid_cap_uri(unsigned_uri, None, false, 0, None)?;
    let sig = sk.sign(CAP_TOKEN_DOMAIN, unsigned_uri.as_bytes())?;
    Ok(format!("{unsigned_uri}&hsig={}", hex_encode(&sig.to_bytes())))
}

/// Parses and verifies a `cap://` or `xp://` capability URI token across all SexOS/X9 organs.
///
/// When `require_hybrid_signed` is `true`, tokens lacking a valid dual `Ed25519 + ML-DSA-87`
/// `&hsig=<hex>` signature over `b"x9.cap.token.v2"` are unconditionally rejected (classical-only,
/// PQ-only, unsigned, or forged tokens all fail).
pub fn verify_hybrid_cap_uri(
    uri: &str,
    authority_vk: Option<&HybridVerifyKey>,
    require_hybrid_signed: bool,
    now_secs: u64,
    required_pku: Option<u8>,
) -> Result<VerifiedCapUri, PqCapErr> {
    if uri.contains('\0') || uri.bytes().any(|b| b < 0x21 || b > 0x7E) {
        return Err(PqCapErr::InvalidPath);
    }

    let (unsigned, hsig_hex) = match uri.rsplit_once("&hsig=") {
        Some((body, sig_hex)) => (body, Some(sig_hex)),
        None => (uri, None),
    };

    if unsigned.contains("&hsig=") || unsigned.contains("?hsig=") {
        return Err(PqCapErr::DuplicateQueryField);
    }

    let hybrid_signed = if let Some(sig_hex) = hsig_hex {
        let vk = authority_vk.ok_or(PqCapErr::InvalidSignature)?;
        let sig_bytes = hex_decode(sig_hex).ok_or(PqCapErr::InvalidSignatureHex)?;
        if sig_bytes.len() != HYBRID_SIG_LEN {
            return Err(PqCapErr::InvalidSignature);
        }
        let sig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| PqCapErr::InvalidSignature)?;
        vk.verify(CAP_TOKEN_DOMAIN, unsigned.as_bytes(), &sig)
            .map_err(|_| PqCapErr::InvalidSignature)?;
        true
    } else {
        if require_hybrid_signed {
            return Err(PqCapErr::MissingHybridSignature);
        }
        false
    };

    let (scheme, rest) = if let Some(r) = unsigned.strip_prefix("cap://") {
        (CapUriScheme::Cap, r)
    } else if let Some(r) = unsigned.strip_prefix("xp://") {
        (CapUriScheme::Xp, r)
    } else {
        return Err(PqCapErr::InvalidScheme);
    };

    let (target_part, query) = rest.split_once('?').ok_or(PqCapErr::MissingOps)?;
    let (authority, raw_path) = match target_part.split_once('/') {
        Some((auth, p)) => (auth, p),
        None => return Err(PqCapErr::InvalidPath),
    };

    if authority.is_empty()
        || authority == "."
        || authority == ".."
        || authority.contains('&')
        || authority.contains('%')
        || authority.contains('\\')
    {
        return Err(PqCapErr::MissingAuthority);
    }

    if raw_path.starts_with('/') || raw_path.contains("//") {
        return Err(PqCapErr::InvalidPath);
    }
    validate_percent_escapes(raw_path)?;
    if raw_path.split('/').any(|seg| seg == "..") {
        return Err(PqCapErr::PathEscape);
    }
    let canonical_path = canonicalize_cap_path(raw_path).ok_or(PqCapErr::InvalidPath)?;
    let organ = classify_organ(authority, &canonical_path);

    let mut ops: Option<&str> = None;
    let mut expires_at: Option<u64> = None;
    let mut pku_domain: Option<u8> = None;

    for kv in query.split('&') {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(PqCapErr::UnknownQueryField);
        };
        match k {
            "ops" => {
                if ops.is_some() {
                    return Err(PqCapErr::DuplicateQueryField);
                }
                if !valid_ops_str(organ, v) {
                    return Err(PqCapErr::InvalidOps);
                }
                ops = Some(v);
            }
            "exp" => {
                if expires_at.is_some() {
                    return Err(PqCapErr::DuplicateQueryField);
                }
                let exp = v.parse::<u64>().map_err(|_| PqCapErr::InvalidExpiry)?;
                expires_at = Some(exp);
            }
            "pku" => {
                if pku_domain.is_some() {
                    return Err(PqCapErr::DuplicateQueryField);
                }
                let pku = v.parse::<u8>().map_err(|_| PqCapErr::InvalidPkuDomain)?;
                if pku == 0 || pku > 15 {
                    return Err(PqCapErr::InvalidPkuDomain);
                }
                pku_domain = Some(pku);
            }
            _ => return Err(PqCapErr::UnknownQueryField),
        }
    }

    let ops = ops.ok_or(PqCapErr::MissingOps)?;
    if let Some(exp) = expires_at {
        if now_secs > exp {
            return Err(PqCapErr::Expired);
        }
    }
    if let (Some(bound), Some(req_pku)) = (pku_domain, required_pku) {
        if bound != req_pku {
            return Err(PqCapErr::PkuMismatch {
                expected: bound,
                got: req_pku,
            });
        }
    }

    Ok(VerifiedCapUri {
        scheme,
        organ,
        authority: authority.to_string(),
        canonical_path,
        ops: ops.to_string(),
        expires_at,
        pku_domain,
        hybrid_signed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_crypt::hybrid::{ED25519_SIG_LEN, MLDSA87_SIG_LEN};

    #[test]
    fn hybrid_cap_uri_verifies_all_organs_and_enforces_pku_exp_and_prefix() {
        let sk = HybridSignKey::from_seeds([0x41; 32], [0x42; 32]);
        let vk = sk.verifying_key();

        let tokens = [
            (
                "cap://sexfiles/zima/backups?ops=rw&exp=2000&pku=5",
                OrganService::Sexfiles,
                "sexfiles",
                "/zima/backups/snap.tar",
                "w",
            ),
            (
                "cap://beau-5090/zebra?ops=ri&exp=2000&pku=7",
                OrganService::Beau5090Zebra,
                "beau-5090",
                "/zebra/infer",
                "i",
            ),
            (
                "cap://zimacube/vault?ops=rwc&exp=2000&pku=4",
                OrganService::ZimacubeVault,
                "zimacube",
                "/vault/blobs/abc",
                "c",
            ),
            (
                "xp://local/sys/gpu?ops=r&exp=2000&pku=3",
                OrganService::LocalSys,
                "local",
                "/sys/gpu/temp",
                "r",
            ),
            (
                "cap://tether/screen?ops=rx&exp=2000&pku=6",
                OrganService::TetherScreen,
                "tether",
                "/screen/live",
                "x",
            ),
        ];

        for (unsigned, expected_organ, auth, target_path, op) in tokens {
            let signed = sign_hybrid_cap_uri(unsigned, &sk).unwrap();
            let parsed = verify_hybrid_cap_uri(&signed, Some(&vk), true, 1500, None).unwrap();
            assert_eq!(parsed.organ, expected_organ);
            assert!(parsed.hybrid_signed);
            assert!(parsed.allows(auth, target_path, op, 1500, parsed.pku_domain));
            assert!(!parsed.allows(auth, "/etc/passwd", op, 1500, parsed.pku_domain));
            assert!(!parsed.allows(auth, target_path, "d", 1500, parsed.pku_domain));
            assert!(!parsed.allows(auth, target_path, op, 2001, parsed.pku_domain));
            assert!(!parsed.allows(auth, target_path, op, 1500, Some(15)));

            // Reject unsigned when require_hybrid_signed = true.
            assert_eq!(
                verify_hybrid_cap_uri(unsigned, Some(&vk), true, 1500, None).unwrap_err(),
                PqCapErr::MissingHybridSignature
            );
        }
    }

    #[test]
    fn rejects_classical_only_pq_only_forged_and_traversal_tokens() {
        let sk = HybridSignKey::from_seeds([0x51; 32], [0x52; 32]);
        let vk = sk.verifying_key();
        let other_vk = HybridSignKey::from_seeds([0x61; 32], [0x62; 32]).verifying_key();

        let unsigned = "cap://sexfiles/media/movies?ops=r&exp=5000&pku=2";
        let signed = sign_hybrid_cap_uri(unsigned, &sk).unwrap();

        // Wrong verifying key rejected.
        assert_eq!(
            verify_hybrid_cap_uri(&signed, Some(&other_vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        // Tampering with ops or path rejected.
        let widened = signed.replacen("ops=r", "ops=rw", 1);
        assert_eq!(
            verify_hybrid_cap_uri(&widened, Some(&vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        // Classical-only (64 bytes = 128 hex chars) rejected.
        let sig_hex = signed.rsplit_once("&hsig=").unwrap().1;
        let classical_only = format!("{unsigned}&hsig={}", &sig_hex[..ED25519_SIG_LEN * 2]);
        assert_eq!(
            verify_hybrid_cap_uri(&classical_only, Some(&vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        // PQ-only (4627 bytes) rejected.
        let pq_only = format!("{unsigned}&hsig={}", &sig_hex[ED25519_SIG_LEN * 2..]);
        assert_eq!(pq_only.rsplit_once("&hsig=").unwrap().1.len(), MLDSA87_SIG_LEN * 2);
        assert_eq!(
            verify_hybrid_cap_uri(&pq_only, Some(&vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        // Corrupting either Ed25519 byte or ML-DSA-87 byte rejected.
        let (prefix, hex) = signed.rsplit_once("&hsig=").unwrap();
        let mut ed_corrupt: Vec<u8> = hex.as_bytes().to_vec();
        ed_corrupt[0] = if ed_corrupt[0] == b'0' { b'1' } else { b'0' };
        let ed_bad = format!("{prefix}&hsig={}", core::str::from_utf8(&ed_corrupt).unwrap());
        assert_eq!(
            verify_hybrid_cap_uri(&ed_bad, Some(&vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        let mut pq_corrupt: Vec<u8> = hex.as_bytes().to_vec();
        pq_corrupt[ED25519_SIG_LEN * 2 + 10] =
            if pq_corrupt[ED25519_SIG_LEN * 2 + 10] == b'0' { b'1' } else { b'0' };
        let pq_bad = format!("{prefix}&hsig={}", core::str::from_utf8(&pq_corrupt).unwrap());
        assert_eq!(
            verify_hybrid_cap_uri(&pq_bad, Some(&vk), true, 1000, Some(2)).unwrap_err(),
            PqCapErr::InvalidSignature
        );

        // Traversal (`..`), percent-encoded traversal/separators, `//`, PKU=0, PKU=16, expired, unknown query field rejected.
        for bad in [
            "cap://sexfiles/../etc?ops=r",
            "cap://beau-5090/zebra/../../root?ops=i",
            "cap://sexfiles/vault/%2e%2e/etc/passwd?ops=r",
            "cap://sexfiles/vault/%2E%2E/etc/passwd?ops=r",
            "cap://sexfiles/vault/%2fetc/passwd?ops=r",
            "cap://sexfiles/vault/%5cetc?ops=r",
            "cap://sexfiles/vault/%2G?ops=r",
            "cap://sexfiles/vault//etc?ops=r",
            "cap://sexfiles//vault/etc?ops=r",
            "cap://local/sys/gpu?ops=r&pku=0",
            "cap://local/sys/gpu?ops=r&pku=16",
            "cap://zimacube/vault?ops=r&root=1",
            "http://sexfiles/a?ops=r",
        ] {
            let err = verify_hybrid_cap_uri(bad, None, false, 1000, None).unwrap_err();
            assert_ne!(err, PqCapErr::MissingHybridSignature);
            assert!(sign_hybrid_cap_uri(bad, &sk).is_err());
        }

        // Expired & PKU mismatch checks.
        assert_eq!(
            verify_hybrid_cap_uri(&signed, Some(&vk), true, 5001, Some(2)).unwrap_err(),
            PqCapErr::Expired
        );
        assert_eq!(
            verify_hybrid_cap_uri(&signed, Some(&vk), true, 1000, Some(9)).unwrap_err(),
            PqCapErr::PkuMismatch {
                expected: 2,
                got: 9
            }
        );
    }
}
