// SPDX-License-Identifier: GPL-3.0-only
//! The `cap://` tokens a session holds, and the checks every file operation passes.
//!
//! Text form (as written in `authorized_keys` `caps="..."`):
//!
//! ```text
//! cap://sexfiles/<path>?ops=<letters>[&exp=<unix seconds>][&hsig=<hex>]
//! cap://<service>[/<path>?ops=<ops>[&exp=<unix seconds>]][&hsig=<hex>]
//! ```
//!
//! `sexfiles` is this machine's file service; `<path>` is a folder (or file) and covers
//! everything below it. Letters are X9's: `r` read/list, `w` write, `c` create,
//! `d` delete/rename. Anything else, or a malformed token, is refused when the file is
//! read, so a typo never widens access. Other services (`cap://sexctl/...`,
//! `cap://beau-5090/zebra?...`, `cap://zimacube/vault?...`, `cap://sexshell`) are
//! validated for `?ops=`/`&exp=`/`&hsig=` integrity and kept for the services that
//! understand them.

use sex_crypt::hybrid::{HybridSignKey, HybridSignature, HybridVerifyKey};

/// Domain string bound into dual-mandatory `Ed25519 + ML-DSA-87` `cap://` signatures.
pub const CAP_TOKEN_DOMAIN: &[u8] = b"x9.cap.token.v2";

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
pub struct FileCap { pub prefix: String, pub ops: Ops, pub expires: Option<u64>, pub hybrid_signed: bool }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapSet { pub files: Vec<FileCap>, pub other: Vec<String>, pub legacy_unsigned: usize }

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.is_empty() || s.len() % 2 != 0 { return None; }
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in s.as_bytes().chunks(2) {
        let nib = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        };
        out.push(nib(pair[0])? << 4 | nib(pair[1])?);
    }
    Some(out)
}

/// Dual-signs an unsigned `cap://` token with `Ed25519 + ML-DSA-87` via `sex-crypt::hybrid`,
/// returning `<unsigned_token>&hsig=<hex>`.
pub fn sign_cap_token(unsigned_token: &str, sk: &HybridSignKey) -> Result<String, String> {
    if unsigned_token.contains("&hsig=") {
        return Err("cap token is already signed".into());
    }
    // Validate syntax before signing so malformed tokens are never attested.
    CapSet::parse_verified(&[unsigned_token.to_string()], None, true)?;
    let sig = sk
        .sign(CAP_TOKEN_DOMAIN, unsigned_token.as_bytes())
        .map_err(|e| format!("hybrid cap sign failed: {e:?}"))?;
    Ok(format!("{unsigned_token}&hsig={}", hex_encode(&sig.to_bytes())))
}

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

fn valid_service_ops(v: &str) -> bool {
    !v.is_empty()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn validate_other_service_cap(raw_token: &str, rest: &str) -> Result<(), String> {
    if let Some((svc_path, query)) = rest.split_once('?') {
        if svc_path.trim_matches('/').is_empty()
            || svc_path.contains('&')
            || clean(svc_path).is_none()
        {
            return Err(format!("{raw_token}: bad service path"));
        }
        let (mut ops, mut expires) = (None::<&str>, None::<u64>);
        for kv in query.split('&') {
            match kv.split_once('=') {
                Some(("ops", v)) if ops.is_none() => {
                    if !valid_service_ops(v) {
                        return Err(format!("{raw_token}: bad ops"));
                    }
                    ops = Some(v);
                }
                Some(("exp", v)) if expires.is_none() => {
                    expires = Some(v.parse().map_err(|_| format!("{raw_token}: bad exp"))?);
                }
                _ => return Err(format!("{raw_token}: unknown or repeated field {kv}")),
            }
        }
        if ops.is_none() {
            return Err(format!("{raw_token}: missing ops"));
        }
    } else if rest.trim_matches('/').is_empty()
        || rest.contains('&')
        || clean(rest).is_none()
    {
        return Err(format!("{raw_token}: bad service cap"));
    }
    Ok(())
}

impl CapSet {
    /// Reads the caps of an authorized key (accepting legacy unsigned tokens for one release
    /// transition; refuses any token carrying an unverified `&hsig=`).
    pub fn parse(tokens: &[String]) -> Result<CapSet, String> {
        Self::parse_verified(tokens, None, true)
    }

    /// Reads and verifies `cap://` tokens. Tokens carrying `&hsig=` must pass dual-mandatory
    /// `Ed25519 + ML-DSA-87` verification against `authority`; unsigned tokens are accepted
    /// only when `allow_legacy_unsigned` is true (one-release transition window).
    pub fn parse_verified(
        tokens: &[String],
        authority: Option<&HybridVerifyKey>,
        allow_legacy_unsigned: bool,
    ) -> Result<CapSet, String> {
        let mut set = CapSet::default();
        for t in tokens {
            let (unsigned, hsig_hex) = match t.rsplit_once("&hsig=") {
                Some((body, sig_hex)) => (body, Some(sig_hex)),
                None => (t.as_str(), None),
            };
            let hybrid_signed = if let Some(sig_hex) = hsig_hex {
                let vk = authority.ok_or_else(|| format!("{t}: hybrid-signed cap requires authority key"))?;
                let sig_bytes = hex_decode(sig_hex).ok_or_else(|| format!("{t}: bad hsig hex"))?;
                let sig = HybridSignature::from_bytes(&sig_bytes).map_err(|_| format!("{t}: bad hsig length"))?;
                vk.verify(CAP_TOKEN_DOMAIN, unsigned.as_bytes(), &sig)
                    .map_err(|_| format!("{t}: invalid Ed25519+ML-DSA-87 cap signature"))?;
                true
            } else {
                if !allow_legacy_unsigned {
                    return Err(format!("{t}: unsigned legacy cap token refused"));
                }
                set.legacy_unsigned += 1;
                false
            };

            let rest = unsigned.strip_prefix("cap://").ok_or_else(|| format!("not a cap:// token: {t}"))?;
            let Some(rest) = rest.strip_prefix("sexfiles/") else {
                validate_other_service_cap(t, rest)?;
                set.other.push(unsigned.to_string());
                continue;
            };
            let (path, query) = rest.split_once('?').ok_or_else(|| format!("{t}: missing ?ops="))?;
            let prefix = clean(path).ok_or_else(|| format!("{t}: bad path"))?;
            let (mut ops, mut expires) = (None, None);
            for kv in query.split('&') {
                match kv.split_once('=') {
                    Some(("ops", v)) if ops.is_none() => ops = Some(Ops::parse(v).ok_or_else(|| format!("{t}: bad ops"))?),
                    Some(("exp", v)) if expires.is_none() => expires = Some(v.parse().map_err(|_| format!("{t}: bad exp"))?),
                    _ => return Err(format!("{t}: unknown or repeated field {kv}")),
                }
            }
            set.files.push(FileCap { prefix, ops: ops.ok_or_else(|| format!("{t}: missing ops"))?, expires, hybrid_signed });
        }
        Ok(set)
    }

    /// Rights over `path` at `now` (unix seconds): the union of every live cap covering it.
    pub fn ops_at(&self, path: &str, now: u64) -> Ops {
        self.files.iter().filter(|c| c.expires.is_none_or(|e| now <= e) && within(path, &c.prefix)).fold(Ops::NONE, |a, c| a.union(c.ops))
    }

    pub fn allows(&self, path: &str, need: Ops, now: u64) -> bool { self.ops_at(path, now).contains(need) }

    /// Checks whether a validated non-`sexfiles` `cap://` service token grants `op`
    /// (either matching named action `ops=restart` or single-letter flag `ops=ri`) at `now`.
    pub fn allows_service(&self, service_path: &str, op: &str, now: u64) -> bool {
        let Some(target) = clean(service_path) else { return false };
        self.other.iter().any(|tok| {
            let Some(rest) = tok.strip_prefix("cap://") else { return false };
            let Some((svc_path, query)) = rest.split_once('?') else { return false };
            let Some(granted) = clean(svc_path) else { return false };
            if !within(&target, &granted) {
                return false;
            }
            let mut ops_val = None;
            let mut expires = None;
            for kv in query.split('&') {
                match kv.split_once('=') {
                    Some(("ops", v)) => ops_val = Some(v),
                    Some(("exp", v)) => expires = v.parse::<u64>().ok(),
                    _ => return false,
                }
            }
            if expires.is_some_and(|e| now > e) {
                return false;
            }
            ops_val.is_some_and(|v| v == op || (op.len() == 1 && v.contains(op)))
        })
    }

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
        for bad in [
            "cap://sexfiles/a?ops=rx",
            "cap://sexfiles/a?ops=rr",
            "cap://sexfiles/a",
            "cap://sexfiles/../a?ops=r",
            "cap://sexfiles/a?ops=r&ops=w",
            "cap://sexfiles/a?ops=r&root=1",
            "cap://beau-5090/../zebra?ops=ri",
            "cap://beau-5090/zebra?ops=ri&exp=bad",
            "cap://beau-5090/zebra?ops=ri&root=1",
            "cap://beau-5090/zebra?exp=100",
            "cap://sexshell&root=1",
            "/etc",
        ] {
            assert!(caps(&[bad]).is_err(), "{bad}");
        }
        assert_eq!(clean("/a/./b//c"), Some("/a/b/c".into()));
        assert_eq!(clean("a/../b"), None);
    }

    #[test]
    fn dual_signed_hybrid_cap_tokens_and_legacy_compat() {
        let sk = HybridSignKey::from_seeds([0x51; 32], [0x52; 32]);
        let vk = sk.verifying_key();

        let unsigned = "cap://sexfiles/zima/backups?ops=rw&exp=2000";
        let signed = sign_cap_token(unsigned, &sk).unwrap();
        assert!(signed.contains("&hsig="));

        // Strict verification succeeds for dual-signed token.
        let set = CapSet::parse_verified(&[signed.clone()], Some(&vk), false).unwrap();
        assert_eq!(set.legacy_unsigned, 0);
        assert!(set.files[0].hybrid_signed);
        assert!(set.allows("/zima/backups/a", Ops::W, 1500));

        // Tampering with ops widens nothing — rejected.
        let tampered = signed.replacen("ops=rw", "ops=rwd", 1);
        assert!(CapSet::parse_verified(&[tampered], Some(&vk), false).is_err());

        // Legacy unsigned token stays readable for one release when allowed, refused when strict.
        let legacy = CapSet::parse_verified(&[unsigned.to_string()], Some(&vk), true).unwrap();
        assert_eq!(legacy.legacy_unsigned, 1);
        assert!(!legacy.files[0].hybrid_signed);
        assert!(CapSet::parse_verified(&[unsigned.to_string()], Some(&vk), false).is_err());
    }

    #[test]
    fn hybrid_cap_tokens_across_all_services() {
        let sk = HybridSignKey::from_seeds([0x61; 32], [0x62; 32]);
        let vk = sk.verifying_key();

        let svc_unsigned = "cap://beau-5090/zebra?ops=ri&exp=2000";
        let svc_signed = sign_cap_token(svc_unsigned, &sk).unwrap();
        let shell_signed = sign_cap_token("cap://sexshell", &sk).unwrap();

        let set = CapSet::parse_verified(&[svc_signed.clone(), shell_signed], Some(&vk), false).unwrap();
        assert_eq!(set.legacy_unsigned, 0);
        assert!(set.other.iter().any(|t| t == "cap://sexshell"));
        assert!(set.allows_service("beau-5090/zebra", "i", 1500));
        assert!(set.allows_service("beau-5090/zebra", "r", 2000));
        assert!(!set.allows_service("beau-5090/zebra", "i", 2001));
        assert!(!set.allows_service("beau-5090/zebra", "w", 1500));

        let tampered_svc = svc_signed.replacen("ops=ri", "ops=rwi", 1);
        assert!(CapSet::parse_verified(&[tampered_svc], Some(&vk), false).is_err());
    }
}
