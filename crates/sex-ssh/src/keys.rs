// SPDX-License-Identifier: GPL-3.0-only
//! Host key signatures and user keys.
use crate::wire::{Reader, Writer};
use crate::Error;
use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256, Sha512};

/// Checks the server's signature over the exchange hash `h` with its host key `blob`.
pub fn verify_host(algorithm: &str, blob: &[u8], sig: &[u8], h: &[u8]) -> Result<(), Error> {
    let bad = Error::HostKeySignature;
    let mut k = Reader::new(blob);
    let mut s = Reader::new(sig);
    let key_type = k.string()?;
    let sig_type = s.string()?;
    if sig_type != algorithm.as_bytes() { return Err(bad); }
    let sig = s.string()?;
    match algorithm {
        "ssh-ed25519" => {
            if key_type != b"ssh-ed25519" { return Err(bad); }
            let pk_bytes = k.string()?;
            if !k.rest().is_empty() || !s.rest().is_empty() { return Err(bad); }
            let pk = ed25519_compact::PublicKey::from_slice(pk_bytes).map_err(|_| bad)?;
            let sig = ed25519_compact::Signature::from_slice(sig).map_err(|_| bad)?;
            pk.verify(h, &sig).map_err(|_| bad)
        }
        "ecdsa-sha2-nistp256" => {
            use p256::ecdsa::{signature::Verifier, Signature, VerifyingKey};
            if key_type != algorithm.as_bytes() || k.string()? != b"nistp256" { return Err(bad); }
            let key = VerifyingKey::from_sec1_bytes(k.string()?).map_err(|_| bad)?;
            let mut rs = Reader::new(sig);
            let (r, s) = (rs.mpint()?, rs.mpint()?);
            if r.len() > 32 || s.len() > 32 { return Err(bad); }
            let mut raw = [0u8; 64];
            raw[32 - r.len()..32].copy_from_slice(r);
            raw[64 - s.len()..].copy_from_slice(s);
            let sig = Signature::from_slice(&raw).map_err(|_| bad)?;
            key.verify(h, &sig).map_err(|_| bad)
        }
        "rsa-sha2-256" | "rsa-sha2-512" => {
            use rsa::{BigUint, Pkcs1v15Sign, RsaPublicKey};
            if key_type != b"ssh-rsa" { return Err(bad); }
            let e = BigUint::from_bytes_be(k.mpint()?);
            let n = BigUint::from_bytes_be(k.mpint()?);
            if n.bits() < 2048 { return Err(bad); }
            let key = RsaPublicKey::new(n, e).map_err(|_| bad)?;
            if algorithm == "rsa-sha2-256" { key.verify(Pkcs1v15Sign::new::<Sha256>(), &Sha256::digest(h), sig) } else { key.verify(Pkcs1v15Sign::new::<Sha512>(), &Sha512::digest(h), sig) }.map_err(|_| bad)
        }
        _ => Err(bad),
    }
}

/// "SHA256:" and the unpadded base64 of the key's SHA-256, as OpenSSH shows it.
pub fn fingerprint(blob: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(blob).into();
    fingerprint_from_digest(&digest)
}

#[inline]
pub(crate) fn fingerprint_from_digest(digest: &[u8; 32]) -> String {
    use base64::Engine;
    let mut buf = [0u8; 50];
    buf[..7].copy_from_slice(b"SHA256:");
    let n = base64::engine::general_purpose::STANDARD_NO_PAD
        .encode_slice(digest, &mut buf[7..])
        .expect("43 bytes for SHA-256 digest");
    debug_assert_eq!(n, 43);
    String::from(core::str::from_utf8(&buf[..7 + n]).expect("ascii"))
}

pub fn base64(b: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(b)
}

const B64_PAD: u8 = 0xfd;
const B64_WS: u8 = 0xfe;
const B64_INV: u8 = 0xff;

const B64_DEC_LUT: [u8; 256] = {
    let mut t = [B64_INV; 256];
    let mut i = 0u8;
    while i < 26 {
        t[(b'A' + i) as usize] = i;
        t[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        t[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'=' as usize] = B64_PAD;
    t[b' ' as usize] = B64_WS;
    t[b'\t' as usize] = B64_WS;
    t[b'\n' as usize] = B64_WS;
    t[0x0c] = B64_WS;
    t[b'\r' as usize] = B64_WS;
    t
};

/// Single-pass LUT base64 decoder into a caller-supplied `Vec<u8>`, stripping ASCII
/// whitespace, accepting padded or unpadded input, and rejecting non-zero trailing bits,
/// >2 `'='` padding bytes, unaligned padding, or trailing garbage after `'='`.
pub(crate) fn unbase64_into(s: &str, out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Some(());
    }
    let max_out = (bytes.len() / 4) * 3 + 3;
    out.reserve(max_out);

    // Fast path: 4-byte quads with no whitespace, padding, or invalid bytes.
    let mut i = 0usize;
    let len = bytes.len();
    while i + 4 <= len {
        let v0 = B64_DEC_LUT[bytes[i] as usize];
        let v1 = B64_DEC_LUT[bytes[i + 1] as usize];
        let v2 = B64_DEC_LUT[bytes[i + 2] as usize];
        let v3 = B64_DEC_LUT[bytes[i + 3] as usize];
        if (v0 | v1 | v2 | v3) & 0x80 != 0 {
            break;
        }
        let w = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.extend_from_slice(&[(w >> 16) as u8, (w >> 8) as u8, w as u8]);
        i += 4;
    }
    if i == len {
        return Some(());
    }

    // Tail / whitespace / padding path (starts on an exact 4-symbol boundary).
    let mut q = [0u8; 4];
    let mut q_len = 0usize;
    let mut pad_count = 0usize;
    for &b in &bytes[i..] {
        let v = B64_DEC_LUT[b as usize];
        if v < 64 {
            if pad_count != 0 {
                return None;
            }
            q[q_len] = v;
            q_len += 1;
            if q_len == 4 {
                let w = ((q[0] as u32) << 18)
                    | ((q[1] as u32) << 12)
                    | ((q[2] as u32) << 6)
                    | (q[3] as u32);
                out.extend_from_slice(&[(w >> 16) as u8, (w >> 8) as u8, w as u8]);
                q_len = 0;
            }
        } else if v == B64_WS {
            continue;
        } else if v == B64_PAD {
            pad_count += 1;
            if pad_count > 2 {
                return None;
            }
        } else {
            return None;
        }
    }

    match (q_len, pad_count) {
        (0, 0) => Some(()),
        (2, 0) | (2, 2) => {
            if (q[1] & 0x0f) != 0 {
                return None;
            }
            out.push((q[0] << 2) | (q[1] >> 4));
            Some(())
        }
        (3, 0) | (3, 1) => {
            if (q[2] & 0x03) != 0 {
                return None;
            }
            out.push((q[0] << 2) | (q[1] >> 4));
            out.push((q[1] << 4) | (q[2] >> 2));
            Some(())
        }
        _ => None,
    }
}

pub fn unbase64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    unbase64_into(s, &mut out)?;
    Some(out)
}

/// An Ed25519 key (a user's, or a server's host key).
#[derive(Clone)]
pub struct Ed25519 { key: ed25519_compact::KeyPair, pub comment: String }

impl Ed25519 {
    pub fn from_seed(seed: [u8; 32]) -> Self { Self { key: ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed)), comment: String::new() } }
    /// Reads an unencrypted OpenSSH private key file ("-----BEGIN OPENSSH PRIVATE KEY-----").
    pub fn from_openssh(text: &str) -> Result<Self, KeyError> {
        let mut body = String::with_capacity(text.len());
        for l in text.lines() {
            if !l.starts_with("-----") {
                body.push_str(l);
            }
        }
        let raw = unbase64(&body).ok_or(KeyError::Format)?;
        let rest = raw.strip_prefix(b"openssh-key-v1\0".as_slice()).ok_or(KeyError::Format)?;
        let mut r = Reader::new(rest);
        let (cipher, kdf, _opts) = (r.string().map_err(|_| KeyError::Format)?, r.string().map_err(|_| KeyError::Format)?, r.string().map_err(|_| KeyError::Format)?);
        if cipher != b"none" || kdf != b"none" { return Err(KeyError::Encrypted); }
        if r.u32().map_err(|_| KeyError::Format)? != 1 { return Err(KeyError::Format); }
        let _public = r.string().map_err(|_| KeyError::Format)?;
        let mut p = Reader::new(r.string().map_err(|_| KeyError::Format)?);
        let f = |_| KeyError::Format;
        if p.u32().map_err(f)? != p.u32().map_err(f)? { return Err(KeyError::Format); }
        if p.string().map_err(f)? != b"ssh-ed25519" { return Err(KeyError::Unsupported); }
        let _pk = p.string().map_err(f)?;
        let sk = p.string().map_err(f)?;
        let comment = String::from_utf8_lossy(p.string().map_err(f)?).into();
        let key = ed25519_compact::KeyPair::from_slice(sk).map_err(|_| KeyError::Format)?;
        Ok(Self { key, comment })
    }
    /// The key as an unencrypted OpenSSH private key file, readable by OpenSSH too.
    pub fn to_openssh(&self, check: u32) -> String {
        let mut private = Writer::with_capacity(136 + self.comment.len());
        private.u32(check).u32(check).string(b"ssh-ed25519").string(&self.key.pk[..]).string(&self.key.sk[..]).string(self.comment.as_bytes());
        let mut p = private.finish();
        let mut i = 1u8;
        while p.len() % 8 != 0 { p.push(i); i += 1; }
        let mut w = Writer::with_capacity(96 + p.len());
        w.raw(b"openssh-key-v1\0").string(b"none").string(b"none").string(b"").u32(1).string(&self.public_blob()).string(&p);
        let b = base64(&w.finish());
        let mut out = String::with_capacity(72 + b.len() + b.len() / 70);
        out.push_str("-----BEGIN OPENSSH PRIVATE KEY-----\n");
        for line in b.as_bytes().chunks(70) { out.push_str(core::str::from_utf8(line).unwrap()); out.push('\n'); }
        out.push_str("-----END OPENSSH PRIVATE KEY-----\n");
        out
    }
    pub fn public_blob(&self) -> Vec<u8> {
        let mut w = Writer::with_capacity(51);
        w.string(b"ssh-ed25519").string(&self.key.pk[..]);
        w.finish()
    }
    /// Encodes this key into an `SSH_AGENTC_ADD_IDENTITY` / `ADD_ID_CONSTRAINED` message
    /// so callers can delegate signing to [`crate::ssh_agent::SshAgent`].
    pub fn to_agent_add_msg(&self, constraints: alloc::vec::Vec<crate::ssh_agent::KeyConstraint>) -> crate::ssh_agent::AgentMsg {
        crate::ssh_agent::AgentMsg::AddIdentity {
            key_type: String::from("ssh-ed25519"),
            public_key: self.key.pk[..].to_vec(),
            secret_key: self.key.sk[..].to_vec(),
            comment: self.comment.clone(),
            constraints,
        }
    }
    /// The line for a server's authorized_keys.
    pub fn authorized_line(&self) -> String {
        use base64::Engine;
        let mut blob = [0u8; 51];
        blob[..4].copy_from_slice(&11u32.to_be_bytes());
        blob[4..15].copy_from_slice(b"ssh-ed25519");
        blob[15..19].copy_from_slice(&32u32.to_be_bytes());
        blob[19..51].copy_from_slice(&self.key.pk[..]);
        let mut line = [0u8; 80];
        line[..12].copy_from_slice(b"ssh-ed25519 ");
        let n = base64::engine::general_purpose::STANDARD
            .encode_slice(&blob, &mut line[12..])
            .expect("68 bytes for 51-byte blob");
        debug_assert_eq!(n, 68);
        String::from(core::str::from_utf8(&line[..12 + n]).expect("ascii"))
    }
    pub fn sign(&self, data: &[u8]) -> Vec<u8> {
        let sig = self.key.sk.sign(data, None);
        let mut w = Writer::with_capacity(83);
        w.string(b"ssh-ed25519").string(&sig[..]);
        w.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyError { Format, Encrypted, Unsupported }
