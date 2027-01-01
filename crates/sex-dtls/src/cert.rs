// SPDX-License-Identifier: GPL-3.0-only
//! Self-signed ECDSA P-256 certificates and their SHA-256 fingerprints.
//!
//! WebRTC does not use a CA chain: each side makes its own certificate and the SDP carries
//! its fingerprint (RFC 8122 a=fingerprint). So we write the smallest X.509 v3 certificate
//! peers accept, and from a peer's certificate we read only its public key.
use alloc::string::String;
use alloc::vec::Vec;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use rand_core::CryptoRngCore;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

const OID_ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const OID_P256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const OID_CN: &[u8] = &[0x55, 0x04, 0x03];

/// A SHA-256 certificate fingerprint, as SDP a=fingerprint:sha-256 carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint(pub [u8; 32]);

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

impl Fingerprint {
    pub fn of(der: &[u8]) -> Fingerprint {
        Fingerprint(Sha256::digest(der).into())
    }

    /// Parse "sha-256 AB:CD:..." or just the colon hex. Other hashes are refused.
    pub fn parse_sdp(s: &str) -> Option<Fingerprint> {
        let s = s.trim();
        let hex = match s.split_once(' ') {
            Some((alg, h)) if alg.eq_ignore_ascii_case("sha-256") => h.trim(),
            Some(_) => return None,
            None => s,
        };
        let bytes = hex.as_bytes();
        // Exact length of 32 colon-separated hex byte pairs: 32 * 2 + 31 = 95.
        if bytes.len() != 95 {
            return None;
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            let o = i * 3;
            if i > 0 && bytes[o - 1] != b':' {
                return None;
            }
            let hi = hex_nibble(bytes[o])?;
            let lo = hex_nibble(bytes[o + 1])?;
            out[i] = (hi << 4) | lo;
        }
        Some(Fingerprint(out))
    }

    /// "sha-256 AB:CD:..." for an SDP a=fingerprint line.
    pub fn to_sdp(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let mut buf = Vec::with_capacity(8 + 95);
        buf.extend_from_slice(b"sha-256 ");
        for (i, &b) in self.0.iter().enumerate() {
            if i > 0 {
                buf.push(b':');
            }
            buf.push(HEX[(b >> 4) as usize]);
            buf.push(HEX[(b & 0x0f) as usize]);
        }
        // SAFETY: `buf` contains only ASCII bytes from `b"sha-256 "`, `b':'`, and `HEX`.
        String::from_utf8(buf).expect("ASCII hex")
    }

    pub fn ct_eq(&self, other: &Fingerprint) -> bool {
        self.0.ct_eq(&other.0).into()
    }
}

/// Our certificate and its key.
#[derive(Clone)]
pub struct Certificate {
    pub der: Vec<u8>,
    pub(crate) key: SigningKey,
}

fn tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(body.len() + 4);
    v.push(tag);
    let n = body.len();
    if n < 0x80 {
        v.push(n as u8);
    } else if n < 0x100 {
        v.extend_from_slice(&[0x81, n as u8]);
    } else {
        v.extend_from_slice(&[0x82, (n >> 8) as u8, n as u8]);
    }
    v.extend_from_slice(body);
    v
}

fn seq(parts: &[&[u8]]) -> Vec<u8> {
    tlv(0x30, &parts.concat())
}

impl Certificate {
    /// A fresh key and a self-signed certificate for it (CN "sexos", valid 2024-2049).
    pub fn generate(rng: &mut impl CryptoRngCore) -> Certificate {
        let key = SigningKey::random(rng);
        let mut serial = [0u8; 8];
        rng.fill_bytes(&mut serial);
        serial[0] = (serial[0] & 0x7f) | 0x01;
        Certificate::build(key, &serial)
    }

    /// Rebuild from a saved 32-byte private key and DER certificate.
    pub fn from_parts(der: Vec<u8>, private_key: &[u8]) -> Option<Certificate> {
        let key = SigningKey::from_slice(private_key).ok()?;
        let pk = public_key(&der)?;
        (pk == *key.verifying_key()).then_some(Certificate { der, key })
    }

    pub fn private_key(&self) -> [u8; 32] {
        self.key.to_bytes().into()
    }

    fn build(key: SigningKey, serial: &[u8]) -> Certificate {
        let alg = seq(&[&tlv(0x06, OID_ECDSA_SHA256)]);
        let name = seq(&[&tlv(0x31, &seq(&[&tlv(0x06, OID_CN), &tlv(0x0c, b"sexos")]))]);
        let validity = seq(&[&tlv(0x17, b"240101000000Z"), &tlv(0x17, b"491231235959Z")]);
        let point = key.verifying_key().to_encoded_point(false);
        let mut bits = Vec::from([0u8]);
        bits.extend_from_slice(point.as_bytes());
        let spki = seq(&[&seq(&[&tlv(0x06, OID_EC_PUBLIC_KEY), &tlv(0x06, OID_P256)]), &tlv(0x03, &bits)]);
        let version = tlv(0xa0, &tlv(0x02, &[2]));
        let tbs = seq(&[&version, &tlv(0x02, serial), &alg, &name, &validity, &name, &spki]);
        let sig: Signature = key.sign(&tbs);
        let mut sbits = Vec::from([0u8]);
        sbits.extend_from_slice(sig.to_der().as_bytes());
        let der = seq(&[&tbs, &alg, &tlv(0x03, &sbits)]);
        Certificate { der, key }
    }

    pub fn fingerprint(&self) -> Fingerprint {
        Fingerprint::of(&self.der)
    }
}

const MAX_DER_DEPTH: usize = 16;

/// One canonical DER element: (tag, body, rest).
fn next(d: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, d) = d.split_first()?;
    // Reject high-tag-number form (multi-byte tags are unused in X.509 certificate structure).
    if (tag & 0x1f) == 0x1f {
        return None;
    }
    let (&l0, mut d) = d.split_first()?;
    let len = if l0 < 0x80 {
        l0 as usize
    } else {
        let k = (l0 & 0x7f) as usize;
        // Reject indefinite length (k == 0), lengths > 3 octets, and truncated length octets.
        if k == 0 || k > 3 || d.len() < k {
            return None;
        }
        // X.690 10.1: definite long-form length must use the minimum number of octets
        // (no leading 0x00) and must encode a length >= 0x80.
        if d[0] == 0 {
            return None;
        }
        let mut n = 0usize;
        for &b in &d[..k] {
            n = (n << 8) | b as usize;
        }
        if n < 0x80 {
            return None;
        }
        d = &d[k..];
        n
    };
    if d.len() < len {
        return None;
    }
    let (body, rest) = d.split_at(len);
    Some((tag, body, rest))
}

/// X.690 8.3.2: DER INTEGER is non-empty with minimal two's-complement sign extension.
fn valid_der_int(b: &[u8]) -> bool {
    if b.is_empty() {
        return false;
    }
    if b.len() >= 2 {
        if b[0] == 0x00 && (b[1] & 0x80) == 0 {
            return false;
        }
        if b[0] == 0xff && (b[1] & 0x80) != 0 {
            return false;
        }
    }
    true
}

/// X.690 8.6 / 11.2.2: DER BIT STRING starts with unused-bit count 0..=7 (0 if empty),
/// and any unused trailing bits in the last octet must be zero.
fn valid_der_bit_string(b: &[u8]) -> bool {
    let Some((&unused, rest)) = b.split_first() else {
        return false;
    };
    if unused > 7 {
        return false;
    }
    if rest.is_empty() {
        return unused == 0;
    }
    if unused > 0 && (rest[rest.len() - 1] & ((1u8 << unused) - 1)) != 0 {
        return false;
    }
    true
}

/// X.690 8.19: DER OBJECT IDENTIFIER is non-empty, each base-128 subidentifier is minimal
/// (never starts with 0x80), and the last byte terminates a subidentifier (MSB == 0).
fn valid_der_oid(b: &[u8]) -> bool {
    if b.is_empty() || (b[b.len() - 1] & 0x80) != 0 {
        return false;
    }
    let mut at_start = true;
    for &byte in b {
        if at_start && byte == 0x80 {
            return false;
        }
        at_start = (byte & 0x80) == 0;
    }
    true
}

/// Validate canonical DER structure recursively with a strict nesting bound.
fn validate_der(mut d: &[u8], depth: usize) -> Option<()> {
    if depth == 0 {
        return None;
    }
    while !d.is_empty() {
        let (tag, body, rest) = next(d)?;
        if (tag & 0x20) != 0 {
            validate_der(body, depth - 1)?;
        } else {
            match tag {
                0x01 => {
                    if body.len() != 1 || (body[0] != 0x00 && body[0] != 0xff) {
                        return None;
                    }
                }
                0x02 => {
                    if !valid_der_int(body) {
                        return None;
                    }
                }
                0x03 => {
                    if !valid_der_bit_string(body) {
                        return None;
                    }
                }
                0x05 => {
                    if !body.is_empty() {
                        return None;
                    }
                }
                0x06 => {
                    if !valid_der_oid(body) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        d = rest;
    }
    Some(())
}

/// The P-256 public key of a certificate. Other key types and non-canonical DER are refused.
pub fn public_key(der: &[u8]) -> Option<VerifyingKey> {
    let (t, cert, trailing) = next(der)?;
    if t != 0x30 || !trailing.is_empty() {
        return None;
    }
    validate_der(cert, MAX_DER_DEPTH)?;

    // Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    let (t_tbs, tbs, cert_rest) = next(cert)?;
    let (t_sig_alg, _, cert_rest) = next(cert_rest)?;
    let (t_sig_val, _, cert_tail) = next(cert_rest)?;
    if t_tbs != 0x30 || t_sig_alg != 0x30 || t_sig_val != 0x03 || !cert_tail.is_empty() {
        return None;
    }

    let mut d = tbs;
    let (t, body, rest) = next(d)?;
    if t == 0xa0 {
        // [0] EXPLICIT Version: v2 (1) or v3 (2); v1 (0) is DEFAULT and omitted in DER.
        let (vt, vbody, vtail) = next(body)?;
        if vt != 0x02 || !vtail.is_empty() || !matches!(vbody, [1] | [2]) {
            return None;
        }
        d = rest;
    }
    // serialNumber (INTEGER)
    let (t_serial, _, rest) = next(d)?;
    if t_serial != 0x02 {
        return None;
    }
    d = rest;
    // signature, issuer, validity, subject (all SEQUENCE)
    for _ in 0..4 {
        let (ft, _, rest) = next(d)?;
        if ft != 0x30 {
            return None;
        }
        d = rest;
    }
    // subjectPublicKeyInfo (SEQUENCE), followed only by optional [1], [2], [3] in order.
    let (t_spki, spki, mut tbs_tail) = next(d)?;
    if t_spki != 0x30 {
        return None;
    }
    let mut last_opt = 0u8;
    while !tbs_tail.is_empty() {
        let (ot, _, next_tail) = next(tbs_tail)?;
        let order = match ot {
            0x81 => 1,
            0x82 => 2,
            0xa3 => 3,
            _ => return None,
        };
        if order <= last_opt {
            return None;
        }
        last_opt = order;
        tbs_tail = next_tail;
    }

    let (t_alg, alg, spki_rest) = next(spki)?;
    if t_alg != 0x30 {
        return None;
    }
    let (t_oid, oid, alg_rest) = next(alg)?;
    let (t_curve, curve, alg_tail) = next(alg_rest)?;
    if t_oid != 0x06 || t_curve != 0x06 || !alg_tail.is_empty() {
        return None;
    }
    if oid != OID_EC_PUBLIC_KEY || curve != OID_P256 {
        return None;
    }
    let (t_bits, bits, spki_tail) = next(spki_rest)?;
    if t_bits != 0x03 || !spki_tail.is_empty() || bits.first() != Some(&0) {
        return None;
    }
    VerifyingKey::from_sec1_bytes(&bits[1..]).ok()
}
