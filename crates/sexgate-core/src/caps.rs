// SPDX-License-Identifier: GPL-3.0-only
//! The `cap://` tokens a session holds, and the checks every file operation passes.
//!
//! Text form (as written in `authorized_keys` `caps="..."` or `xsh_authorized`):
//!
//! ```text
//! cap://sexfiles/<path>?ops=<letters>[&exp=<unix seconds>][&hsig=<hex>]
//! ```
//!
//! `sexfiles` is this machine's file service; `<path>` is a folder (or file) and covers
//! everything below it. Letters are X9's: `r` read/list, `w` write, `c` create,
//! `d` delete/rename. Anything else, or a malformed token, is refused when the file is
//! read, so a typo never widens access. Other services (`cap://sexctl/...`,
//! `cap://sexshell`) are kept for the daemons that understand them and grant nothing here.
//!
//! ## Post-Quantum Hybrid Signatures (`&hsig=<hex>`)
//!
//! Under [`CapPolicy`], tokens may carry a CNSA 2.0 hybrid Ed25519 + ML-DSA-87 signature
//! (`&hsig=<hex>`, or `?hsig=<hex>` when no other query parameters are present) signed
//! under domain [`CAP_TOKEN_V2_DOMAIN`] (`b"x9.cap.token.v2"`). Legacy classical
//! Ed25519-only tokens (`&sig=<hex>`, domain [`CAP_TOKEN_V1_DOMAIN`]) can be accepted
//! during migration when `cap_tokens_signed_only` is enabled without `require_pq_hsig`,
//! or audited via [`CapEnforcementMode::Audit`].

use sex_ssh::keys::{verify_host, Ed25519};
use sex_ssh::wire::{Reader, Writer};
use xsh::keys::{Fingerprint, Identity, PublicIdentity, ED_PUBLIC, ED_SIGNATURE, SIGNATURE_LEN};
use xsh::Rng;

/// Domain separator for legacy v1 classical Ed25519 capability tokens (`&sig=<hex>`).
pub const CAP_TOKEN_V1_DOMAIN: &[u8] = b"x9.cap.token.v1";

/// Domain separator for v2 post-quantum hybrid capability tokens (`&hsig=<hex>`,
/// Ed25519 + ML-DSA-87).
pub const CAP_TOKEN_V2_DOMAIN: &[u8] = b"x9.cap.token.v2";

/// Policy governing cryptographic authentication of `cap://` capability tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapPolicy {
    /// When `true`, unsigned `cap://` tokens are disallowed.
    pub cap_tokens_signed_only: bool,
    /// When `true`, every `cap://` token must carry a verified post-quantum hybrid
    /// `&hsig=<hex>` signature (Ed25519 + ML-DSA-87 under [`CAP_TOKEN_V2_DOMAIN`]).
    pub require_pq_hsig: bool,
}

impl CapPolicy {
    /// Legacy permissive policy: unsigned tokens are allowed, though any signature
    /// present on a token is still cryptographically verified.
    pub const fn permissive() -> Self {
        Self { cap_tokens_signed_only: false, require_pq_hsig: false }
    }

    /// Require signed capability tokens (either classical `&sig=` or PQ hybrid `&hsig=`).
    pub const fn signed_only() -> Self {
        Self { cap_tokens_signed_only: true, require_pq_hsig: false }
    }

    /// Require post-quantum hybrid `&hsig=` signatures on all capability tokens.
    pub const fn strict_pq() -> Self {
        Self { cap_tokens_signed_only: true, require_pq_hsig: true }
    }
}

/// Whether [`CapPolicy`] violations reject the token set or emit structured audit events.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CapEnforcementMode {
    /// Record policy findings (unsigned or classical-only tokens) without rejecting the
    /// token set. Malformed tokens and cryptographically invalid signatures are still
    /// strictly rejected.
    Audit,
    /// Strictly reject any token violating [`CapPolicy`].
    #[default]
    Enforce,
}

/// Classification of a [`CapPolicy`] violation observed in [`CapEnforcementMode::Audit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapAuditKind {
    /// Token carries neither `&hsig=` nor `&sig=` while signing is required.
    UnsignedToken,
    /// Token carries only a classical Ed25519 `&sig=` while `require_pq_hsig` is set.
    ClassicalSigOnly,
}

/// One policy finding emitted during [`CapEnforcementMode::Audit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapAuditEvent {
    pub token: String,
    pub kind: CapAuditKind,
    pub message: String,
}

/// Result of parsing capability tokens under a [`CapPolicy`] and [`CapEnforcementMode`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedCapSet {
    pub caps: CapSet,
    /// Policy violations observed in [`CapEnforcementMode::Audit`] (always empty in `Enforce`).
    pub audit_events: Vec<CapAuditEvent>,
    /// Tokens verified with a post-quantum hybrid `&hsig=` signature.
    pub pq_verified_count: usize,
    /// Tokens verified with a classical Ed25519 `&sig=` signature only.
    pub classical_verified_count: usize,
    /// Unsigned tokens accepted by policy or audit mode.
    pub unsigned_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ops(u8);

impl Ops {
    pub const R: Ops = Ops(1);
    pub const W: Ops = Ops(2);
    pub const C: Ops = Ops(4);
    pub const D: Ops = Ops(8);
    pub const NONE: Ops = Ops(0);
    pub fn parse(letters: &str) -> Option<Ops> {
        let mut v = 0u8;
        for ch in letters.chars() {
            let bit = match ch { 'r' => 1, 'w' => 2, 'c' => 4, 'd' => 8, _ => return None };
            if v & bit != 0 { return None; }
            v |= bit;
        }
        Some(Ops(v))
    }
    pub fn union(self, o: Ops) -> Ops { Ops(self.0 | o.0) }
    pub fn contains(self, o: Ops) -> bool { self.0 & o.0 == o.0 }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCap { pub prefix: String, pub ops: Ops, pub expires: Option<u64> }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapSet { pub files: Vec<FileCap>, pub other: Vec<String> }

/// Normalises a path: absolute, no `.`/`..`/empty segments. `None` if it tries to climb.
pub fn clean(path: &str) -> Option<String> {
    if path.contains('\0') { return None; }
    let mut out: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg { "" | "." => {}, ".." => return None, s => out.push(s) }
    }
    Some(format!("/{}", out.join("/")))
}

fn within(path: &str, prefix: &str) -> bool {
    prefix == "/" || path == prefix || (path.starts_with(prefix) && path.as_bytes().get(prefix.len()) == Some(&b'/'))
}

enum TokenSig {
    None,
    ClassicalEd25519([u8; ED_SIGNATURE]),
    PqHybrid(Vec<u8>),
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    let raw = hex.as_bytes();
    if raw.is_empty() || raw.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)? as u8;
        let lo = (pair[1] as char).to_digit(16)? as u8;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Canonical domain-separated signing payload for v2 post-quantum hybrid `&hsig=` tokens:
/// `b"x9.cap.token.v2\0" || unsigned_token_bytes`.
pub fn cap_token_v2_signing_message(unsigned_token: &str) -> Vec<u8> {
    let mut msg = Vec::with_capacity(CAP_TOKEN_V2_DOMAIN.len() + 1 + unsigned_token.len());
    msg.extend_from_slice(CAP_TOKEN_V2_DOMAIN);
    msg.push(0);
    msg.extend_from_slice(unsigned_token.as_bytes());
    msg
}

/// Canonical domain-separated signing payload for legacy v1 classical `&sig=` tokens:
/// `b"x9.cap.token.v1\0" || unsigned_token_bytes`.
pub fn cap_token_v1_signing_message(unsigned_token: &str) -> Vec<u8> {
    let mut msg = Vec::with_capacity(CAP_TOKEN_V1_DOMAIN.len() + 1 + unsigned_token.len());
    msg.extend_from_slice(CAP_TOKEN_V1_DOMAIN);
    msg.push(0);
    msg.extend_from_slice(unsigned_token.as_bytes());
    msg
}

/// Bounds untrusted token text echoed into error messages so a multi-MiB
/// malformed token cannot trigger a matching heap allocation or log flood.
fn token_preview(token: &str) -> &str {
    const MAX_PREVIEW: usize = 64;
    if token.len() <= MAX_PREVIEW {
        return token;
    }
    let mut end = MAX_PREVIEW;
    while end > 0 && !token.is_char_boundary(end) {
        end -= 1;
    }
    &token[..end]
}

fn split_token_signature(token: &str) -> Result<(String, TokenSig), String> {
    if !token.starts_with("cap://") {
        return Err(format!("not a cap:// token: {}", token_preview(token)));
    }
    let Some((base, query)) = token.split_once('?') else {
        return Ok((token.to_string(), TokenSig::None));
    };

    let mut kept: Vec<&str> = Vec::new();
    let mut hsig_hex: Option<&str> = None;
    let mut sig_hex: Option<&str> = None;

    for kv in query.split('&') {
        match kv.split_once('=') {
            Some(("hsig", v)) => {
                if hsig_hex.is_some() {
                    return Err(format!("{}: repeated hsig field", token_preview(token)));
                }
                hsig_hex = Some(v);
            }
            Some(("sig", v)) => {
                if sig_hex.is_some() {
                    return Err(format!("{}: repeated sig field", token_preview(token)));
                }
                sig_hex = Some(v);
            }
            _ => kept.push(kv),
        }
    }

    if hsig_hex.is_some() && sig_hex.is_some() {
        return Err(format!("{}: cannot combine sig and hsig on one token", token_preview(token)));
    }

    let unsigned = if kept.is_empty() {
        base.to_string()
    } else {
        format!("{base}?{}", kept.join("&"))
    };

    if let Some(hex) = hsig_hex {
        let expected_hex_len = SIGNATURE_LEN * 2;
        if hex.len() != expected_hex_len {
            return Err(format!(
                "{}: bad hsig length (expected {SIGNATURE_LEN} bytes, got {} hex chars)",
                token_preview(token),
                hex.len()
            ));
        }
        let bytes = decode_hex(hex).ok_or_else(|| format!("{}: bad hsig hex", token_preview(token)))?;
        if bytes.len() != SIGNATURE_LEN {
            return Err(format!(
                "{}: bad hsig length (expected {SIGNATURE_LEN} bytes, got {})",
                token_preview(token),
                bytes.len()
            ));
        }
        return Ok((unsigned, TokenSig::PqHybrid(bytes)));
    }

    if let Some(hex) = sig_hex {
        let expected_hex_len = ED_SIGNATURE * 2;
        if hex.len() != expected_hex_len {
            return Err(format!(
                "{}: bad sig length (expected {ED_SIGNATURE} bytes, got {} hex chars)",
                token_preview(token),
                hex.len()
            ));
        }
        let bytes = decode_hex(hex).ok_or_else(|| format!("{}: bad sig hex", token_preview(token)))?;
        let arr: [u8; ED_SIGNATURE] = bytes.try_into().map_err(|v: Vec<u8>| {
            format!(
                "{}: bad sig length (expected {ED_SIGNATURE} bytes, got {})",
                token_preview(token),
                v.len()
            )
        })?;
        return Ok((unsigned, TokenSig::ClassicalEd25519(arr)));
    }

    Ok((unsigned, TokenSig::None))
}

fn parse_unsigned_sexfiles(unsigned: &str, original: &str) -> Result<Option<FileCap>, String> {
    let preview = token_preview(original);
    let rest = unsigned
        .strip_prefix("cap://")
        .ok_or_else(|| format!("not a cap:// token: {preview}"))?;
    let Some(rest) = rest.strip_prefix("sexfiles/") else {
        return Ok(None);
    };
    let (path, query) = rest.split_once('?').ok_or_else(|| format!("{preview}: missing ?ops="))?;
    let prefix = clean(path).ok_or_else(|| format!("{preview}: bad path"))?;
    let (mut ops, mut expires) = (None, None);
    for kv in query.split('&') {
        match kv.split_once('=') {
            Some(("ops", v)) if ops.is_none() => {
                ops = Some(Ops::parse(v).ok_or_else(|| format!("{preview}: bad ops"))?)
            }
            Some(("exp", v)) if expires.is_none() => {
                expires = Some(v.parse().map_err(|_| format!("{preview}: bad exp"))?)
            }
            _ => return Err(format!("{preview}: unknown or repeated field {}", token_preview(kv))),
        }
    }
    Ok(Some(FileCap {
        prefix,
        ops: ops.ok_or_else(|| format!("{preview}: missing ops"))?,
        expires,
    }))
}

fn verify_ed25519_against_identity(
    issuer: &PublicIdentity,
    msg: &[u8],
    sig: &[u8; ED_SIGNATURE],
) -> bool {
    let encoded = issuer.encode();
    if encoded.len() < ED_PUBLIC {
        return false;
    }
    let mut pk_w = Writer::new();
    pk_w.string(b"ssh-ed25519").string(&encoded[..ED_PUBLIC]);
    let pk_blob = pk_w.finish();

    let mut sig_w = Writer::new();
    sig_w.string(b"ssh-ed25519").string(sig);
    let sig_blob = sig_w.finish();

    verify_host("ssh-ed25519", &pk_blob, &sig_blob, msg).is_ok()
}

/// Signs an unsigned `cap://` token with a post-quantum hybrid Ed25519 + ML-DSA-87
/// signature (`&hsig=<hex>`, or `?hsig=<hex>` if the token has no query string)
/// under [`CAP_TOKEN_V2_DOMAIN`] (`b"x9.cap.token.v2"`).
pub fn sign_cap_token_pq(
    unsigned_token: &str,
    issuer: &Identity,
    rng: Rng,
) -> Result<String, String> {
    let (clean_unsigned, existing_sig) = split_token_signature(unsigned_token)?;
    if !matches!(existing_sig, TokenSig::None) {
        return Err(format!("{unsigned_token}: token already carries a signature"));
    }
    let _ = parse_unsigned_sexfiles(&clean_unsigned, unsigned_token)?;
    let msg = cap_token_v2_signing_message(&clean_unsigned);
    let sig = issuer.sign(&msg, rng);
    let sep = if clean_unsigned.contains('?') { '&' } else { '?' };
    Ok(format!("{clean_unsigned}{sep}hsig={}", encode_hex(&sig)))
}

/// Signs an unsigned `cap://` token with a legacy classical Ed25519 signature
/// (`&sig=<hex>`, or `?sig=<hex>` if the token has no query string) under
/// [`CAP_TOKEN_V1_DOMAIN`].
pub fn sign_cap_token_classical(unsigned_token: &str, issuer: &Ed25519) -> Result<String, String> {
    let (clean_unsigned, existing_sig) = split_token_signature(unsigned_token)?;
    if !matches!(existing_sig, TokenSig::None) {
        return Err(format!("{unsigned_token}: token already carries a signature"));
    }
    let _ = parse_unsigned_sexfiles(&clean_unsigned, unsigned_token)?;
    let msg = cap_token_v1_signing_message(&clean_unsigned);
    let ssh_sig = issuer.sign(&msg);
    let mut r = Reader::new(&ssh_sig);
    let _alg = r.string().map_err(|_| String::from("failed to decode ed25519 signature"))?;
    let raw_sig = r.string().map_err(|_| String::from("failed to decode ed25519 signature"))?;
    if raw_sig.len() != ED_SIGNATURE {
        return Err(format!("unexpected ed25519 signature length {}", raw_sig.len()));
    }
    let sep = if clean_unsigned.contains('?') { '&' } else { '?' };
    Ok(format!("{clean_unsigned}{sep}sig={}", encode_hex(raw_sig)))
}

/// Validates a single `cap://` token's post-quantum hybrid `&hsig=<hex>` signature
/// under [`CAP_TOKEN_V2_DOMAIN`] against `trusted_issuers`, returning the verifying
/// issuer's SHA-384 [`Fingerprint`].
pub fn validate_hsig(token: &str, trusted_issuers: &[PublicIdentity]) -> Result<Fingerprint, String> {
    let (unsigned, sig) = split_token_signature(token)?;
    let _ = parse_unsigned_sexfiles(&unsigned, token)?;
    let TokenSig::PqHybrid(sig_bytes) = sig else {
        return Err(format!("{token}: missing post-quantum &hsig="));
    };
    let msg = cap_token_v2_signing_message(&unsigned);
    for issuer in trusted_issuers {
        if issuer.verify(&msg, &sig_bytes) {
            return Ok(issuer.fingerprint());
        }
    }
    Err(format!("{token}: hsig verification failed against trusted issuers"))
}

impl CapSet {
    /// Reads the caps of an authorized key under the legacy permissive policy.
    /// Errors name the first bad token.
    pub fn parse(tokens: &[String]) -> Result<CapSet, String> {
        Self::parse_with_policy(tokens, CapPolicy::permissive(), CapEnforcementMode::Enforce, &[])
            .map(|verified| verified.caps)
    }

    /// Reads and validates `cap://` tokens under [`CapPolicy`] and [`CapEnforcementMode`].
    ///
    /// - Present `&hsig=<hex>` signatures are always cryptographically verified against
    ///   `trusted_issuers` under [`CAP_TOKEN_V2_DOMAIN`] (`b"x9.cap.token.v2"`).
    /// - Present `&sig=<hex>` signatures are always cryptographically verified against
    ///   the Ed25519 half of `trusted_issuers` under [`CAP_TOKEN_V1_DOMAIN`].
    /// - Malformed tokens and forged/untrusted signatures are always rejected, even in
    ///   [`CapEnforcementMode::Audit`].
    /// - Policy violations (unsigned tokens when `cap_tokens_signed_only` or
    ///   `require_pq_hsig` is set, or classical-only `&sig=` when `require_pq_hsig`
    ///   is set) return `Err` in [`CapEnforcementMode::Enforce`] and append a
    ///   [`CapAuditEvent`] in [`CapEnforcementMode::Audit`].
    pub fn parse_with_policy(
        tokens: &[String],
        policy: CapPolicy,
        mode: CapEnforcementMode,
        trusted_issuers: &[PublicIdentity],
    ) -> Result<VerifiedCapSet, String> {
        let mut out = VerifiedCapSet::default();

        for t in tokens {
            let (unsigned, sig) = split_token_signature(t)?;
            let parsed_file = parse_unsigned_sexfiles(&unsigned, t)?;

            match sig {
                TokenSig::PqHybrid(sig_bytes) => {
                    let msg = cap_token_v2_signing_message(&unsigned);
                    let verified = trusted_issuers.iter().any(|issuer| issuer.verify(&msg, &sig_bytes));
                    if !verified {
                        return Err(format!("{t}: hsig verification failed against trusted issuers"));
                    }
                    out.pq_verified_count += 1;
                }
                TokenSig::ClassicalEd25519(sig_bytes) => {
                    let msg = cap_token_v1_signing_message(&unsigned);
                    let verified = trusted_issuers
                        .iter()
                        .any(|issuer| verify_ed25519_against_identity(issuer, &msg, &sig_bytes));
                    if !verified {
                        return Err(format!("{t}: sig verification failed against trusted issuers"));
                    }
                    if policy.require_pq_hsig {
                        let reason = "classical &sig= violates require_pq_hsig policy (upgrade to &hsig=)";
                        match mode {
                            CapEnforcementMode::Enforce => return Err(format!("{t}: {reason}")),
                            CapEnforcementMode::Audit => out.audit_events.push(CapAuditEvent {
                                token: t.clone(),
                                kind: CapAuditKind::ClassicalSigOnly,
                                message: reason.into(),
                            }),
                        }
                    }
                    out.classical_verified_count += 1;
                }
                TokenSig::None => {
                    if policy.require_pq_hsig || policy.cap_tokens_signed_only {
                        let reason = if policy.require_pq_hsig {
                            "unsigned token violates require_pq_hsig policy"
                        } else {
                            "unsigned token violates cap_tokens_signed_only policy"
                        };
                        match mode {
                            CapEnforcementMode::Enforce => return Err(format!("{t}: {reason}")),
                            CapEnforcementMode::Audit => out.audit_events.push(CapAuditEvent {
                                token: t.clone(),
                                kind: CapAuditKind::UnsignedToken,
                                message: reason.into(),
                            }),
                        }
                    }
                    out.unsigned_count += 1;
                }
            }

            match parsed_file {
                Some(fc) => out.caps.files.push(fc),
                None => out.caps.other.push(unsigned),
            }
        }

        Ok(out)
    }

    /// Rights over `path` at `now` (unix seconds): the union of every live cap covering it.
    pub fn ops_at(&self, path: &str, now: u64) -> Ops {
        self.files.iter().filter(|c| c.expires.is_none_or(|e| now <= e) && within(path, &c.prefix)).fold(Ops::NONE, |a, c| a.union(c.ops))
    }

    pub fn allows(&self, path: &str, need: Ops, now: u64) -> bool { self.ops_at(path, now).contains(need) }

    /// Where a session starts: the first file cap's folder.
    pub fn home(&self) -> String { self.files.first().map_or_else(|| "/".into(), |c| c.prefix.clone()) }

    /// Is `path` an ancestor of a granted folder (so it may be listed to reach it)?
    pub fn leads_to_grant(&self, path: &str, now: u64) -> bool {
        self.files.iter().any(|c| c.expires.is_none_or(|e| now <= e) && within(&c.prefix, path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn caps(t: &[&str]) -> Result<CapSet, String> { CapSet::parse(&t.iter().map(|s| s.to_string()).collect::<Vec<_>>()) }

    fn det_rng(seed: u64) -> impl FnMut(&mut [u8]) {
        let mut s = seed | 1;
        move |buf: &mut [u8]| {
            for b in buf {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = s as u8;
            }
        }
    }

    fn issuer_from_byte(tag: u8) -> (Identity, Ed25519) {
        let seed = [tag; xsh::keys::SEED_LEN];
        let id = Identity::from_seed(&seed);
        let ed_seed: [u8; 32] = seed[..32].try_into().unwrap();
        let ed = Ed25519::from_seed(ed_seed);
        (id, ed)
    }

    #[test]
    fn parses_and_checks() {
        let c = caps(&["cap://sexfiles/zima/backups?ops=rw", "cap://sexfiles/pub?ops=r&exp=100", "cap://sexctl/pods/edge?ops=restart"]).unwrap();
        assert_eq!(c.other, ["cap://sexctl/pods/edge?ops=restart"]);
        assert!(c.allows("/zima/backups/x/y", Ops::W, 0));
        assert!(!c.allows("/zima/backups2", Ops::R, 0));
        assert!(!c.allows("/zima", Ops::R, 0));
        assert!(c.allows("/pub/a", Ops::R, 100));
        assert!(!c.allows("/pub/a", Ops::R, 101), "expired");
        assert!(!c.allows("/zima/backups/f", Ops::D, 0));
        assert_eq!(c.home(), "/zima/backups");
        assert!(c.leads_to_grant("/zima", 0) && c.leads_to_grant("/", 0) && !c.leads_to_grant("/etc", 0));
    }

    #[test]
    fn refuses_anything_odd() {
        for bad in ["cap://sexfiles/a?ops=rx", "cap://sexfiles/a?ops=rr", "cap://sexfiles/a", "cap://sexfiles/../a?ops=r", "cap://sexfiles/a?ops=r&ops=w", "cap://sexfiles/a?ops=r&root=1", "/etc"] {
            assert!(caps(&[bad]).is_err(), "{bad}");
        }
        assert_eq!(clean("/a/./b//c"), Some("/a/b/c".into()));
        assert_eq!(clean("a/../b"), None);
    }

    #[test]
    fn pq_hsig_sign_validate_and_strict_enforce() {
        let (issuer, _) = issuer_from_byte(0x42);
        let (other_issuer, _) = issuer_from_byte(0x99);
        let trusted = [issuer.public().clone()];
        let mut rng = det_rng(0x1234_5678);

        let file_tok = sign_cap_token_pq("cap://sexfiles/zima/backups?ops=rw&exp=500", &issuer, &mut rng).unwrap();
        let shell_tok = sign_cap_token_pq("cap://sexshell", &issuer, &mut rng).unwrap();
        let ctl_tok = sign_cap_token_pq("cap://sexctl/pods/edge?ops=restart", &issuer, &mut rng).unwrap();

        assert!(file_tok.contains("&hsig="));
        assert!(shell_tok.contains("?hsig="));
        assert_eq!(validate_hsig(&file_tok, &trusted).unwrap(), issuer.public().fingerprint());
        assert!(validate_hsig(&file_tok, &[other_issuer.public().clone()]).is_err());

        let verified = CapSet::parse_with_policy(
            &[file_tok.clone(), shell_tok.clone(), ctl_tok.clone()],
            CapPolicy::strict_pq(),
            CapEnforcementMode::Enforce,
            &trusted,
        )
        .unwrap();
        assert_eq!(verified.pq_verified_count, 3);
        assert_eq!(verified.classical_verified_count, 0);
        assert_eq!(verified.unsigned_count, 0);
        assert!(verified.audit_events.is_empty());
        assert!(verified.caps.allows("/zima/backups/doc.txt", Ops::W, 500));
        assert!(!verified.caps.allows("/zima/backups/doc.txt", Ops::R, 501));
        assert_eq!(verified.caps.other, ["cap://sexshell", "cap://sexctl/pods/edge?ops=restart"]);

        // Domain separation: raw signature without CAP_TOKEN_V2_DOMAIN must fail.
        let unsigned = "cap://sexfiles/zima/backups?ops=r";
        let raw_sig = issuer.sign(unsigned.as_bytes(), &mut rng);
        let wrong_domain_tok = format!("{unsigned}&hsig={}", encode_hex(&raw_sig));
        assert!(validate_hsig(&wrong_domain_tok, &trusted).is_err());

        // Tampering with ops, path, or signature hex invalidates &hsig=.
        let tampered_ops = file_tok.replacen("ops=rw", "ops=rwcd", 1);
        assert!(validate_hsig(&tampered_ops, &trusted).is_err());
        let mut tampered_sig = file_tok.clone();
        let last = tampered_sig.pop().unwrap();
        tampered_sig.push(if last == '0' { '1' } else { '0' });
        assert!(validate_hsig(&tampered_sig, &trusted).is_err());
    }

    #[test]
    fn cap_policy_audit_vs_enforce_modes() {
        let (issuer, ed) = issuer_from_byte(0x11);
        let trusted = [issuer.public().clone()];
        let mut rng = det_rng(0xCAFE_BABE);

        let unsigned_tok = String::from("cap://sexfiles/pub?ops=r");
        let classical_tok = sign_cap_token_classical("cap://sexfiles/team?ops=rw", &ed).unwrap();
        let pq_tok = sign_cap_token_pq("cap://sexfiles/vault?ops=rwcd", &issuer, &mut rng).unwrap();

        // 1. signed_only (cap_tokens_signed_only=true, require_pq_hsig=false):
        //    - Enforce rejects unsigned, accepts classical + PQ.
        assert!(CapSet::parse_with_policy(
            &[unsigned_tok.clone()],
            CapPolicy::signed_only(),
            CapEnforcementMode::Enforce,
            &trusted,
        )
        .is_err());
        let signed_ok = CapSet::parse_with_policy(
            &[classical_tok.clone(), pq_tok.clone()],
            CapPolicy::signed_only(),
            CapEnforcementMode::Enforce,
            &trusted,
        )
        .unwrap();
        assert_eq!(signed_ok.classical_verified_count, 1);
        assert_eq!(signed_ok.pq_verified_count, 1);
        assert!(signed_ok.audit_events.is_empty());

        // 2. strict_pq (cap_tokens_signed_only=true, require_pq_hsig=true):
        //    - Enforce rejects both unsigned and classical-only tokens.
        assert!(CapSet::parse_with_policy(
            &[unsigned_tok.clone()],
            CapPolicy::strict_pq(),
            CapEnforcementMode::Enforce,
            &trusted,
        )
        .is_err());
        assert!(CapSet::parse_with_policy(
            &[classical_tok.clone()],
            CapPolicy::strict_pq(),
            CapEnforcementMode::Enforce,
            &trusted,
        )
        .is_err());

        // 3. Audit mode under strict_pq accepts unsigned & classical-only while recording
        //    exact audit events, AND still parses all granted caps cleanly.
        let audited = CapSet::parse_with_policy(
            &[unsigned_tok.clone(), classical_tok.clone(), pq_tok.clone()],
            CapPolicy::strict_pq(),
            CapEnforcementMode::Audit,
            &trusted,
        )
        .unwrap();
        assert_eq!(audited.unsigned_count, 1);
        assert_eq!(audited.classical_verified_count, 1);
        assert_eq!(audited.pq_verified_count, 1);
        assert_eq!(audited.audit_events.len(), 2);
        assert_eq!(audited.audit_events[0].kind, CapAuditKind::UnsignedToken);
        assert_eq!(audited.audit_events[1].kind, CapAuditKind::ClassicalSigOnly);
        assert!(audited.caps.allows("/pub/readme", Ops::R, 0));
        assert!(audited.caps.allows("/team/notes", Ops::W, 0));
        assert!(audited.caps.allows("/vault/key", Ops::D, 0));

        // 4. Forged/corrupted &hsig= is STILL rejected even in Audit mode!
        let mut forged = pq_tok.clone();
        let tail = forged.pop().unwrap();
        forged.push(if tail == 'a' { 'b' } else { 'a' });
        assert!(CapSet::parse_with_policy(
            &[forged],
            CapPolicy::strict_pq(),
            CapEnforcementMode::Audit,
            &trusted,
        )
        .is_err());

        // 5. Malformed hsig / dual sig+hsig / repeated hsig are always rejected.
        let bad_hex = String::from("cap://sexfiles/a?ops=r&hsig=not_hex");
        let short_hex = String::from("cap://sexfiles/a?ops=r&hsig=deadbeef");
        let combined = format!("{classical_tok}&hsig={}", "00".repeat(SIGNATURE_LEN));
        let repeated = format!("{pq_tok}&hsig={}", "00".repeat(SIGNATURE_LEN));
        for bad in [bad_hex, short_hex, combined, repeated] {
            assert!(CapSet::parse_with_policy(
                &[bad],
                CapPolicy::permissive(),
                CapEnforcementMode::Audit,
                &trusted,
            )
            .is_err());
        }
    }
}
