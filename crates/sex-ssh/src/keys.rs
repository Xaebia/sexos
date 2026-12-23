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
    let mut s = String::from("SHA256:");
    s.push_str(&base64(&Sha256::digest(blob)));
    s.trim_end_matches('=').into()
}

pub fn base64(b: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(b)
}
pub fn unbase64(s: &str) -> Option<Vec<u8>> {
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    use base64::{alphabet::STANDARD, Engine};
    const ENGINE: GeneralPurpose = GeneralPurpose::new(
        &STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(false),
    );
    let compact: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if compact.is_empty() {
        return Some(Vec::new());
    }
    let eq_pos = compact.iter().position(|&c| c == b'=');
    let body = match eq_pos {
        Some(pos) => {
            let pad = &compact[pos..];
            // Reject any non-'=' garbage after padding, >2 '=', or unaligned padded length.
            if pad.len() > 2 || !pad.iter().all(|&c| c == b'=') || compact.len() % 4 != 0 {
                return None;
            }
            &compact[..pos]
        }
        None => {
            if compact.len() % 4 == 1 {
                return None;
            }
            &compact[..]
        }
    };
    if body.len() % 4 == 1 {
        return None;
    }
    ENGINE.decode(body).ok()
}

/// An Ed25519 key (a user's, or a server's host key).
#[derive(Clone)]
pub struct Ed25519 { key: ed25519_compact::KeyPair, pub comment: String }

impl Ed25519 {
    pub fn from_seed(seed: [u8; 32]) -> Self { Self { key: ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed)), comment: String::new() } }
    /// Reads an unencrypted OpenSSH private key file ("-----BEGIN OPENSSH PRIVATE KEY-----").
    pub fn from_openssh(text: &str) -> Result<Self, KeyError> {
        let body: String = text.lines().filter(|l| !l.starts_with("-----")).collect();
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
        let mut private = Writer::new();
        private.u32(check).u32(check).string(b"ssh-ed25519").string(&self.key.pk[..]).string(&self.key.sk[..]).string(self.comment.as_bytes());
        let mut p = private.finish();
        let mut i = 1u8;
        while p.len() % 8 != 0 { p.push(i); i += 1; }
        let mut w = Writer::new();
        w.raw(b"openssh-key-v1\0").string(b"none").string(b"none").string(b"").u32(1).string(&self.public_blob()).string(&p);
        let b = base64(&w.finish());
        let mut out = String::from("-----BEGIN OPENSSH PRIVATE KEY-----\n");
        for line in b.as_bytes().chunks(70) { out.push_str(core::str::from_utf8(line).unwrap()); out.push('\n'); }
        out.push_str("-----END OPENSSH PRIVATE KEY-----\n");
        out
    }
    pub fn public_blob(&self) -> Vec<u8> { let mut w = Writer::new(); w.string(b"ssh-ed25519").string(&self.key.pk[..]); w.finish() }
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
    pub fn authorized_line(&self) -> String { let mut s = String::from("ssh-ed25519 "); s.push_str(&base64(&self.public_blob())); s }
    pub fn sign(&self, data: &[u8]) -> Vec<u8> {
        let sig = self.key.sk.sign(data, None);
        let mut w = Writer::new();
        w.string(b"ssh-ed25519").string(&sig[..]);
        w.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyError { Format, Encrypted, Unsupported }
