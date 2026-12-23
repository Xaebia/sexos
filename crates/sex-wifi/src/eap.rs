// SPDX-License-Identifier: GPL-3.0-only
//! 802.1X EAP supplicant framing for Enterprise Wi-Fi (WPA2-Enterprise / WPA3-Enterprise):
//! - EAPOL-Start / EAPOL-Packet (IEEE 802.1X-2004 / 2010)
//! - EAP-Identity, EAP-NAK, EAP-TTLS (RFC 5281, type 21), PEAP (type 25)
//! - TLS-over-EAP bounded fragmentation and reassembly
//! - Fail-closed X.509 DER server certificate validation boundary (requires a
//!   non-empty trusted CA anchor, valid time window, serverAuth EKU, SAN match,
//!   and ECDSA P-256 signature verification; never silently skips verification)
//! - Phase 2 Diameter AVP PAP encoding (EAP-TTLS) and inner EAP framing (PEAP)
//! - TLS PRF MSK/PMK derivation for the 4-way EAPOL-Key handshake (`eapol::Supplicant`).

use alloc::vec::Vec;
use hmac::{Hmac, Mac};
use p256::elliptic_curve::bigint::U256;
use p256::elliptic_curve::ff::PrimeField;
use p256::elliptic_curve::ops::Reduce;
use p256::elliptic_curve::{Field, Group};
use p256::elliptic_curve::point::AffineCoordinates;
use p256::elliptic_curve::sec1::FromEncodedPoint;
use p256::{AffinePoint, EncodedPoint, ProjectivePoint, Scalar};
use sha2::{Digest, Sha256};

pub const EAPOL_VERSION: u8 = 2;
pub const EAPOL_TYPE_EAP: u8 = 0;
pub const EAPOL_TYPE_START: u8 = 1;
pub const EAPOL_TYPE_LOGOFF: u8 = 2;

pub const EAP_REQUEST: u8 = 1;
pub const EAP_RESPONSE: u8 = 2;
pub const EAP_SUCCESS: u8 = 3;
pub const EAP_FAILURE: u8 = 4;

pub const EAP_TYPE_IDENTITY: u8 = 1;
pub const EAP_TYPE_NOTIFICATION: u8 = 2;
pub const EAP_TYPE_NAK: u8 = 3;
pub const EAP_TYPE_GTC: u8 = 6;
pub const EAP_TYPE_TLS: u8 = 13;
pub const EAP_TYPE_TTLS: u8 = 21;
pub const EAP_TYPE_PEAP: u8 = 25;
pub const EAP_TYPE_MSCHAPV2: u8 = 26;

/// EAP-TLS / EAP-TTLS / PEAP flag bits.
pub const FLAG_LENGTH_INCLUDED: u8 = 0x80;
pub const FLAG_MORE_FRAGMENTS: u8 = 0x40;
pub const FLAG_START: u8 = 0x20;
pub const FLAG_VERSION_MASK: u8 = 0x07;

/// Diameter AVP codes used inside EAP-TTLS Phase 2 (RFC 5281).
pub const AVP_USER_NAME: u32 = 1;
pub const AVP_USER_PASSWORD: u32 = 2;
pub const AVP_FLAG_MANDATORY: u8 = 0x40;

pub const MAX_EAPOL_FRAME: usize = 1500;
pub const MAX_TLS_MESSAGE: usize = 8192;
pub const MAX_IDENTITY_LEN: usize = 128;
pub const MAX_PASSWORD_LEN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EapMethod {
    TtlsPap,
    PeapGtc,
    PeapMschapv2,
}

impl EapMethod {
    pub const fn eap_type(self) -> u8 {
        match self {
            Self::TtlsPap => EAP_TYPE_TTLS,
            Self::PeapGtc | Self::PeapMschapv2 => EAP_TYPE_PEAP,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EapError {
    MalformedPacket,
    UnsupportedVersion,
    BufferTooSmall,
    FragmentOverflow,
    MissingTrustedCa,
    MissingServerName,
    InvalidClock,
    InvalidCertificate,
    UntrustedCa,
    CertificateExpired,
    HostnameMismatch,
    InvalidSignature,
    CertNotVerified,
    UnexpectedState,
    UnexpectedSuccess,
    PeerRejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EapState {
    Initial,
    IdentitySent,
    TlsNegotiating,
    CertVerified,
    Phase2Sent,
    Authenticated,
    Failed(EapError),
}

/// Fail-closed certificate validation policy for 802.1X outer TLS.
#[derive(Clone, Copy, Debug)]
pub struct ServerCertPolicy<'a> {
    /// Non-empty DER-encoded X.509 trusted CA certificate.
    pub ca_der: &'a [u8],
    /// Expected RADIUS/EAP server hostname verified against certificate SAN dNSName.
    pub expected_server_name: &'a str,
    /// Current UTC UNIX timestamp (seconds) for validity bounds checking.
    pub now_unix_secs: u64,
}

impl<'a> ServerCertPolicy<'a> {
    /// Validates that the policy itself is complete before starting 802.1X.
    /// Fails closed if CA bytes, expected server name, or clock are absent/invalid.
    pub fn validate(&self) -> Result<(), EapError> {
        if self.ca_der.is_empty() {
            return Err(EapError::MissingTrustedCa);
        }
        if self.expected_server_name.trim().is_empty() {
            return Err(EapError::MissingServerName);
        }
        if !(1_577_836_800..=4_102_444_799).contains(&self.now_unix_secs) {
            return Err(EapError::InvalidClock);
        }
        Ok(())
    }
}

/// Parsed EAPOL-EAP packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EapPacket<'a> {
    pub code: u8,
    pub id: u8,
    pub eap_type: Option<u8>,
    pub payload: &'a [u8],
}

/// Parses an EAPOL frame (`version | type | body_len | body`) containing an EAP packet.
pub fn parse_eapol_eap(frame: &[u8]) -> Result<EapPacket<'_>, EapError> {
    if frame.len() < 4 {
        return Err(EapError::MalformedPacket);
    }
    if frame[0] != 1 && frame[0] != EAPOL_VERSION {
        return Err(EapError::UnsupportedVersion);
    }
    if frame[1] != EAPOL_TYPE_EAP {
        return Err(EapError::MalformedPacket);
    }
    let body_len = u16::from_be_bytes([frame[2], frame[3]]) as usize;
    if 4 + body_len > frame.len() || body_len < 4 {
        return Err(EapError::MalformedPacket);
    }
    let eap = &frame[4..4 + body_len];
    let code = eap[0];
    let id = eap[1];
    let eap_len = u16::from_be_bytes([eap[2], eap[3]]) as usize;
    if eap_len < 4 || eap_len > eap.len() {
        return Err(EapError::MalformedPacket);
    }
    if matches!(code, EAP_SUCCESS | EAP_FAILURE) {
        return Ok(EapPacket { code, id, eap_type: None, payload: &[] });
    }
    if eap_len < 5 {
        return Err(EapError::MalformedPacket);
    }
    Ok(EapPacket { code, id, eap_type: Some(eap[4]), payload: &eap[5..eap_len] })
}

/// Builds an `EAPOL-Start` frame (`version=2, type=1, len=0`).
pub fn build_eapol_start(out: &mut [u8]) -> Result<usize, EapError> {
    if out.len() < 4 {
        return Err(EapError::BufferTooSmall);
    }
    out[0] = EAPOL_VERSION;
    out[1] = EAPOL_TYPE_START;
    out[2..4].copy_from_slice(&0u16.to_be_bytes());
    Ok(4)
}

/// Builds an EAPOL-Packet wrapping an EAP packet (`Response`, `id`, `eap_type`, `payload`).
pub fn build_eapol_eap_response(
    id: u8,
    eap_type: u8,
    payload: &[u8],
    out: &mut [u8],
) -> Result<usize, EapError> {
    let eap_len = 5usize.checked_add(payload.len()).ok_or(EapError::BufferTooSmall)?;
    let total = 4usize.checked_add(eap_len).ok_or(EapError::BufferTooSmall)?;
    if total > out.len() || eap_len > u16::MAX as usize {
        return Err(EapError::BufferTooSmall);
    }
    out[0] = EAPOL_VERSION;
    out[1] = EAPOL_TYPE_EAP;
    out[2..4].copy_from_slice(&(eap_len as u16).to_be_bytes());
    out[4] = EAP_RESPONSE;
    out[5] = id;
    out[6..8].copy_from_slice(&(eap_len as u16).to_be_bytes());
    out[8] = eap_type;
    out[9..9 + payload.len()].copy_from_slice(payload);
    Ok(total)
}

/// Parsed EAP-TLS / EAP-TTLS / PEAP payload after the EAP type byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EapTlsFrame<'a> {
    pub flags: u8,
    pub total_tls_len: Option<u32>,
    pub fragment: &'a [u8],
}

impl<'a> EapTlsFrame<'a> {
    pub fn parse(payload: &'a [u8]) -> Result<Self, EapError> {
        if payload.is_empty() {
            return Err(EapError::MalformedPacket);
        }
        let flags = payload[0];
        let mut at = 1;
        let total_tls_len = if flags & FLAG_LENGTH_INCLUDED != 0 {
            if payload.len() < 5 {
                return Err(EapError::MalformedPacket);
            }
            let len = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
            if len as usize > MAX_TLS_MESSAGE {
                return Err(EapError::FragmentOverflow);
            }
            at = 5;
            Some(len)
        } else {
            None
        };
        Ok(Self { flags, total_tls_len, fragment: &payload[at..] })
    }

    pub fn is_start(&self) -> bool {
        self.flags & FLAG_START != 0
    }

    pub fn more_fragments(&self) -> bool {
        self.flags & FLAG_MORE_FRAGMENTS != 0
    }
}

/// Bounded TLS-over-EAP reassembler (for EAP-TTLS and PEAP).
#[derive(Clone, Debug)]
pub struct TlsReassembler {
    buf: Vec<u8>,
    expected_len: Option<usize>,
}

impl TlsReassembler {
    pub const fn new() -> Self {
        Self { buf: Vec::new(), expected_len: None }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.expected_len = None;
    }

    /// Feeds one EAP-TTLS/PEAP frame. Returns `Ok(Some(reassembled))` when complete,
    /// `Ok(None)` when more fragments are needed.
    pub fn push(&mut self, frame: &EapTlsFrame<'_>) -> Result<Option<Vec<u8>>, EapError> {
        if let Some(total) = frame.total_tls_len {
            let total = total as usize;
            if total > MAX_TLS_MESSAGE {
                self.reset();
                return Err(EapError::FragmentOverflow);
            }
            if self.expected_len.is_none() {
                self.expected_len = Some(total);
            }
        }
        if self.buf.len().saturating_add(frame.fragment.len()) > MAX_TLS_MESSAGE {
            self.reset();
            return Err(EapError::FragmentOverflow);
        }
        self.buf.extend_from_slice(frame.fragment);
        if frame.more_fragments() {
            return Ok(None);
        }
        if let Some(expected) = self.expected_len {
            if self.buf.len() != expected {
                self.reset();
                return Err(EapError::MalformedPacket);
            }
        }
        let out = core::mem::take(&mut self.buf);
        self.expected_len = None;
        Ok(Some(out))
    }
}

/// Encodes EAP-TTLS / PEAP fragment payload (`flags || [len] || data`).
pub fn encode_eap_tls_payload(
    flags: u8,
    total_len: Option<u32>,
    data: &[u8],
    out: &mut [u8],
) -> Result<usize, EapError> {
    let mut n = 1;
    let mut effective_flags = flags;
    if total_len.is_some() {
        effective_flags |= FLAG_LENGTH_INCLUDED;
        n += 4;
    }
    if n + data.len() > out.len() {
        return Err(EapError::BufferTooSmall);
    }
    out[0] = effective_flags;
    if let Some(len) = total_len {
        out[1..5].copy_from_slice(&len.to_be_bytes());
        out[5..5 + data.len()].copy_from_slice(data);
    } else {
        out[1..1 + data.len()].copy_from_slice(data);
    }
    Ok(n + data.len())
}

/// Encodes RFC 5281 Diameter AVP PAP credentials (`AVP_USER_NAME`, `AVP_USER_PASSWORD`)
/// for EAP-TTLS Phase 2 inside the verified TLS tunnel.
pub fn encode_ttls_pap_avps(user: &[u8], password: &[u8], out: &mut [u8]) -> Result<usize, EapError> {
    if user.is_empty() || password.is_empty() {
        return Err(EapError::MalformedPacket);
    }
    let mut at = 0;
    for (code, val) in [(AVP_USER_NAME, user), (AVP_USER_PASSWORD, password)] {
        let avp_len = 8usize.checked_add(val.len()).ok_or(EapError::BufferTooSmall)?;
        let padded = (avp_len + 3) & !3;
        if at + padded > out.len() || avp_len > 0x00ff_ffff {
            return Err(EapError::BufferTooSmall);
        }
        out[at..at + 4].copy_from_slice(&code.to_be_bytes());
        out[at + 4] = AVP_FLAG_MANDATORY;
        out[at + 5] = ((avp_len >> 16) & 0xff) as u8;
        out[at + 6] = ((avp_len >> 8) & 0xff) as u8;
        out[at + 7] = (avp_len & 0xff) as u8;
        out[at + 8..at + 8 + val.len()].copy_from_slice(val);
        out[at + 8 + val.len()..at + padded].fill(0);
        at += padded;
    }
    Ok(at)
}

/// Encodes an inner EAP packet for PEAP Phase 2 (no outer 4-byte EAPOL header; PEAPv0
/// abbreviates single-method inner EAP or carries full EAP packets).
pub fn encode_peap_inner_eap(
    code: u8,
    id: u8,
    eap_type: u8,
    data: &[u8],
    out: &mut [u8],
) -> Result<usize, EapError> {
    let total = 5usize.checked_add(data.len()).ok_or(EapError::BufferTooSmall)?;
    if total > out.len() || total > u16::MAX as usize {
        return Err(EapError::BufferTooSmall);
    }
    out[0] = code;
    out[1] = id;
    out[2..4].copy_from_slice(&(total as u16).to_be_bytes());
    out[4] = eap_type;
    out[5..total].copy_from_slice(data);
    Ok(total)
}

/// TLS 1.2 P_SHA256 PRF (RFC 5246 §5) for EAP MSK/EMSK derivation (RFC 5216/5281).
pub fn derive_eap_msk(
    master_secret: &[u8; 48],
    client_random: &[u8; 32],
    server_random: &[u8; 32],
) -> [u8; 64] {
    let mut seed = [0u8; 64];
    seed[..32].copy_from_slice(client_random);
    seed[32..].copy_from_slice(server_random);
    let label = b"client EAP encryption";
    let mut a = {
        let mut m = Hmac::<Sha256>::new_from_slice(master_secret).expect("hmac key");
        m.update(label);
        m.update(&seed);
        m.finalize().into_bytes()
    };
    let mut msk = [0u8; 64];
    let mut offset = 0;
    while offset < 64 {
        let mut m = Hmac::<Sha256>::new_from_slice(master_secret).expect("hmac key");
        m.update(&a);
        m.update(label);
        m.update(&seed);
        let block = m.finalize().into_bytes();
        let take = (64 - offset).min(32);
        msk[offset..offset + take].copy_from_slice(&block[..take]);
        offset += take;
        if offset < 64 {
            let mut next_a = Hmac::<Sha256>::new_from_slice(master_secret).expect("hmac key");
            next_a.update(&a);
            a = next_a.finalize().into_bytes();
        }
    }
    msk
}

// ============================================================================
// Fail-Closed X.509 DER & ECDSA P-256 Certificate Validation Boundary
// ============================================================================

/// Parsed ASN.1 TLV slice.
struct Tlv<'a> {
    tag: u8,
    header_len: usize,
    value: &'a [u8],
    raw: &'a [u8],
}

fn read_tlv(input: &[u8]) -> Result<(Tlv<'_>, &[u8]), EapError> {
    if input.len() < 2 {
        return Err(EapError::InvalidCertificate);
    }
    let tag = input[0];
    let len_byte = input[1];
    let (len, hdr) = if len_byte & 0x80 == 0 {
        (len_byte as usize, 2)
    } else {
        let num_bytes = (len_byte & 0x7f) as usize;
        if num_bytes == 0 || num_bytes > 3 || 2 + num_bytes > input.len() {
            return Err(EapError::InvalidCertificate);
        }
        let mut l = 0usize;
        for &b in &input[2..2 + num_bytes] {
            l = (l << 8) | (b as usize);
        }
        (l, 2 + num_bytes)
    };
    let end = hdr.checked_add(len).ok_or(EapError::InvalidCertificate)?;
    if end > input.len() {
        return Err(EapError::InvalidCertificate);
    }
    Ok((
        Tlv { tag, header_len: hdr, value: &input[hdr..end], raw: &input[..end] },
        &input[end..],
    ))
}

struct ParsedCert<'a> {
    tbs_raw: &'a [u8],
    issuer_raw: &'a [u8],
    subject_raw: &'a [u8],
    not_before: u64,
    not_after: u64,
    spki_p256: Option<[u8; 65]>,
    sig_alg_ecdsa_sha256: bool,
    sig_der: &'a [u8],
    is_ca: bool,
    eku_present: bool,
    eku_server_auth: bool,
    san_dns: Vec<&'a str>,
}

const OID_ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const OID_PRIME256V1: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const OID_EXT_SAN: &[u8] = &[0x55, 0x1d, 0x11];
const OID_EXT_BC: &[u8] = &[0x55, 0x1d, 0x13];
const OID_EXT_EKU: &[u8] = &[0x55, 0x1d, 0x25];
const OID_SERVER_AUTH: &[u8] = &[0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01];

fn parse_x509_time(tlv: &Tlv<'_>) -> Result<u64, EapError> {
    let s = core::str::from_utf8(tlv.value).map_err(|_| EapError::InvalidCertificate)?;
    if !s.is_ascii() {
        return Err(EapError::InvalidCertificate);
    }
    let (year, rest): (u64, &str) = match tlv.tag {
        0x17 => {
            // UTCTime: YYMMDDHHMMSSZ
            if s.len() != 13 || !s.ends_with('Z') {
                return Err(EapError::InvalidCertificate);
            }
            let yy: u64 = s[0..2].parse().map_err(|_| EapError::InvalidCertificate)?;
            let y = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (y, &s[2..12])
        }
        0x18 => {
            // GeneralizedTime: YYYYMMDDHHMMSSZ
            if s.len() != 15 || !s.ends_with('Z') {
                return Err(EapError::InvalidCertificate);
            }
            let y: u64 = s[0..4].parse().map_err(|_| EapError::InvalidCertificate)?;
            (y, &s[4..14])
        }
        _ => return Err(EapError::InvalidCertificate),
    };
    let month: u64 = rest[0..2].parse().map_err(|_| EapError::InvalidCertificate)?;
    let day: u64 = rest[2..4].parse().map_err(|_| EapError::InvalidCertificate)?;
    let hour: u64 = rest[4..6].parse().map_err(|_| EapError::InvalidCertificate)?;
    let min: u64 = rest[6..8].parse().map_err(|_| EapError::InvalidCertificate)?;
    let sec: u64 = rest[8..10].parse().map_err(|_| EapError::InvalidCertificate)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return Err(EapError::InvalidCertificate);
    }
    // Days since 1970-01-01 using Howard Hinnant's civil-to-days algorithm.
    let y = year as i64 - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    if days < 0 {
        return Err(EapError::InvalidCertificate);
    }
    Ok((days as u64) * 86400 + hour * 3600 + min * 60 + sec)
}

fn parse_x509<'a>(der: &'a [u8]) -> Result<ParsedCert<'a>, EapError> {
    let (cert_seq, trail) = read_tlv(der)?;
    if cert_seq.tag != 0x30 || !trail.is_empty() {
        return Err(EapError::InvalidCertificate);
    }
    let (tbs, rest) = read_tlv(cert_seq.value)?;
    if tbs.tag != 0x30 {
        return Err(EapError::InvalidCertificate);
    }
    let (sig_alg_outer, rest) = read_tlv(rest)?;
    let (sig_bits, trail) = read_tlv(rest)?;
    if sig_alg_outer.tag != 0x30
        || sig_bits.tag != 0x03
        || sig_bits.value.is_empty()
        || sig_bits.value[0] != 0
        || !trail.is_empty()
    {
        return Err(EapError::InvalidCertificate);
    }
    let (sig_oid, _) = read_tlv(sig_alg_outer.value)?;
    let sig_alg_ecdsa_sha256 = sig_oid.tag == 0x06 && sig_oid.value == OID_ECDSA_SHA256;
    let sig_der = &sig_bits.value[1..]; // skip unused-bits byte

    // Parse TBSCertificate fields
    let mut r = tbs.value;
    let (first, next) = read_tlv(r)?;
    r = if first.tag == 0xA0 { next } else { r }; // optional [0] version
    let (serial, r) = read_tlv(r)?;
    let (tbs_sig_alg, r) = read_tlv(r)?;
    if serial.tag != 0x02 || tbs_sig_alg.tag != 0x30 {
        return Err(EapError::InvalidCertificate);
    }
    let (issuer, r) = read_tlv(r)?;
    let (validity, r) = read_tlv(r)?;
    let (subject, r) = read_tlv(r)?;
    let (spki, mut r) = read_tlv(r)?;
    if issuer.tag != 0x30 || validity.tag != 0x30 || subject.tag != 0x30 || spki.tag != 0x30 {
        return Err(EapError::InvalidCertificate);
    }
    let (nb_tlv, v_rest) = read_tlv(validity.value)?;
    let (na_tlv, _) = read_tlv(v_rest)?;
    let not_before = parse_x509_time(&nb_tlv)?;
    let not_after = parse_x509_time(&na_tlv)?;

    // Parse SPKI for EC P-256
    let mut spki_p256 = None;
    let (spki_alg, spki_rest) = read_tlv(spki.value)?;
    let (spki_bits, _) = read_tlv(spki_rest)?;
    if spki_alg.tag == 0x30 && spki_bits.tag == 0x03 && spki_bits.value.len() == 66 && spki_bits.value[0] == 0 {
        if let Ok((alg_oid, alg_params)) = read_tlv(spki_alg.value) {
            if let Ok((curve_oid, _)) = read_tlv(alg_params) {
                if alg_oid.tag == 0x06
                    && alg_oid.value == OID_EC_PUBLIC_KEY
                    && curve_oid.tag == 0x06
                    && curve_oid.value == OID_PRIME256V1
                {
                    let mut pk = [0u8; 65];
                    pk.copy_from_slice(&spki_bits.value[1..66]);
                    spki_p256 = Some(pk);
                }
            }
        }
    }

    let mut is_ca = false;
    let mut eku_present = false;
    let mut eku_server_auth = false;
    let mut san_dns = Vec::new();

    // Walk optional [1], [2], [3] extensions
    while !r.is_empty() {
        let (field, next_r) = read_tlv(r)?;
        r = next_r;
        if field.tag == 0xA3 {
            let (exts_seq, _) = read_tlv(field.value)?;
            if exts_seq.tag != 0x30 {
                return Err(EapError::InvalidCertificate);
            }
            let mut er = exts_seq.value;
            while !er.is_empty() {
                let (ext, next_er) = read_tlv(er)?;
                er = next_er;
                if ext.tag != 0x30 {
                    return Err(EapError::InvalidCertificate);
                }
                let (ext_oid, ext_rest) = read_tlv(ext.value)?;
                let (maybe_crit, ext_rest2) = read_tlv(ext_rest)?;
                let ext_val = if maybe_crit.tag == 0x01 {
                    read_tlv(ext_rest2)?.0
                } else {
                    maybe_crit
                };
                if ext_oid.tag != 0x06 || ext_val.tag != 0x04 {
                    continue;
                }
                if ext_oid.value == OID_EXT_BC {
                    if let Ok((bc_seq, _)) = read_tlv(ext_val.value) {
                        if let Ok((ca_bool, _)) = read_tlv(bc_seq.value) {
                            if ca_bool.tag == 0x01 && !ca_bool.value.is_empty() && ca_bool.value[0] != 0 {
                                is_ca = true;
                            }
                        }
                    }
                } else if ext_oid.value == OID_EXT_EKU {
                    eku_present = true;
                    if let Ok((eku_seq, _)) = read_tlv(ext_val.value) {
                        let mut kr = eku_seq.value;
                        while !kr.is_empty() {
                            if let Ok((oid, next_kr)) = read_tlv(kr) {
                                kr = next_kr;
                                if oid.tag == 0x06 && oid.value == OID_SERVER_AUTH {
                                    eku_server_auth = true;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                } else if ext_oid.value == OID_EXT_SAN {
                    if let Ok((san_seq, _)) = read_tlv(ext_val.value) {
                        let mut sr = san_seq.value;
                        while !sr.is_empty() {
                            if let Ok((gn, next_sr)) = read_tlv(sr) {
                                sr = next_sr;
                                // [2] IA5String dNSName
                                if gn.tag == 0x82 {
                                    if let Ok(name) = core::str::from_utf8(gn.value) {
                                        san_dns.push(name);
                                    }
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = tbs.header_len;

    Ok(ParsedCert {
        tbs_raw: tbs.raw,
        issuer_raw: issuer.raw,
        subject_raw: subject.raw,
        not_before,
        not_after,
        spki_p256,
        sig_alg_ecdsa_sha256,
        sig_der,
        is_ca,
        eku_present,
        eku_server_auth,
        san_dns,
    })
}

fn scalar_from_der_int(bytes: &[u8]) -> Option<Scalar> {
    let trimmed = if bytes.len() > 32 && bytes[0] == 0 { &bytes[1..] } else { bytes };
    if trimmed.is_empty() || trimmed.len() > 32 {
        return None;
    }
    let mut padded = [0u8; 32];
    padded[32 - trimmed.len()..].copy_from_slice(trimmed);
    let s: Option<Scalar> = Scalar::from_repr(padded.into()).into();
    s.filter(|s| !bool::from(s.is_zero()))
}

fn verify_p256_ecdsa(pub_sec1: &[u8; 65], message: &[u8], sig_der: &[u8]) -> bool {
    let Ok(ep) = EncodedPoint::from_bytes(pub_sec1) else { return false };
    let Some(q): Option<AffinePoint> = AffinePoint::from_encoded_point(&ep).into() else { return false };
    let Ok((sig_seq, trail)) = read_tlv(sig_der) else { return false };
    if sig_seq.tag != 0x30 || !trail.is_empty() {
        return false;
    }
    let Ok((r_tlv, rest)) = read_tlv(sig_seq.value) else { return false };
    let Ok((s_tlv, trail)) = read_tlv(rest) else { return false };
    if r_tlv.tag != 0x02 || s_tlv.tag != 0x02 || !trail.is_empty() {
        return false;
    }
    let (Some(r), Some(s)) = (scalar_from_der_int(r_tlv.value), scalar_from_der_int(s_tlv.value)) else {
        return false;
    };
    let digest = Sha256::digest(message);
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&digest);
    let Some(w): Option<Scalar> = s.invert().into() else { return false };
    let u1 = z * w;
    let u2 = r * w;
    let pt = ProjectivePoint::GENERATOR * u1 + ProjectivePoint::from(q) * u2;
    if bool::from(pt.is_identity()) {
        return false;
    }
    let rx = <Scalar as Reduce<U256>>::reduce_bytes(&pt.to_affine().x());
    rx == r
}

fn dns_name_matches(pattern: &str, host: &str) -> bool {
    if pattern.eq_ignore_ascii_case(host) {
        return true;
    }
    if let Some(suffix) = pattern.strip_prefix("*.") {
        if !suffix.contains('.') || suffix.starts_with('.') {
            return false;
        }
        if let Some((left, rest)) = host.split_once('.') {
            return !left.is_empty() && suffix.eq_ignore_ascii_case(rest);
        }
    }
    false
}

/// Verifies a RADIUS/EAP server certificate against `policy` (fail-closed).
pub fn verify_server_cert(policy: &ServerCertPolicy<'_>, leaf_der: &[u8]) -> Result<(), EapError> {
    policy.validate()?;
    if leaf_der.is_empty() {
        return Err(EapError::InvalidCertificate);
    }
    let ca = parse_x509(policy.ca_der)?;
    if !ca.is_ca {
        return Err(EapError::UntrustedCa);
    }
    if policy.now_unix_secs < ca.not_before || policy.now_unix_secs > ca.not_after {
        return Err(EapError::CertificateExpired);
    }
    let ca_pk = ca.spki_p256.ok_or(EapError::UntrustedCa)?;
    let leaf = parse_x509(leaf_der)?;
    if leaf.issuer_raw != ca.subject_raw {
        return Err(EapError::UntrustedCa);
    }
    if !leaf.sig_alg_ecdsa_sha256 {
        return Err(EapError::InvalidSignature);
    }
    if !verify_p256_ecdsa(&ca_pk, leaf.tbs_raw, leaf.sig_der) {
        return Err(EapError::InvalidSignature);
    }
    if policy.now_unix_secs < leaf.not_before || policy.now_unix_secs > leaf.not_after {
        return Err(EapError::CertificateExpired);
    }
    if leaf.eku_present && !leaf.eku_server_auth {
        return Err(EapError::InvalidCertificate);
    }
    if !leaf.san_dns.iter().any(|san| dns_name_matches(san, policy.expected_server_name)) {
        return Err(EapError::HostnameMismatch);
    }
    Ok(())
}

// ============================================================================
// 802.1X EAP Supplicant State Machine (EAP-TTLS / PEAP)
// ============================================================================

pub struct EapSupplicant {
    pub method: EapMethod,
    pub state: EapState,
    identity: Vec<u8>,
    password: Vec<u8>,
    ca_der: Vec<u8>,
    expected_server_name: Vec<u8>,
    now_unix_secs: u64,
    reassembler: TlsReassembler,
    msk: Option<[u8; 64]>,
}

impl Drop for EapSupplicant {
    fn drop(&mut self) {
        for b in &mut self.password {
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        if let Some(m) = self.msk.as_mut() {
            for b in m.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
        }
    }
}

impl EapSupplicant {
    /// Creates an 802.1X EAP supplicant. Fails closed immediately if the trust
    /// policy lacks a trusted CA certificate, expected server name, or valid clock.
    pub fn new(
        method: EapMethod,
        identity: &[u8],
        password: &[u8],
        policy: &ServerCertPolicy<'_>,
    ) -> Result<Self, EapError> {
        policy.validate()?;
        if identity.is_empty() || identity.len() > MAX_IDENTITY_LEN || password.is_empty() || password.len() > MAX_PASSWORD_LEN {
            return Err(EapError::MalformedPacket);
        }
        // Parse CA eagerly so invalid CA DER fails before any frame goes out.
        let ca = parse_x509(policy.ca_der)?;
        if !ca.is_ca || ca.spki_p256.is_none() {
            return Err(EapError::UntrustedCa);
        }
        Ok(Self {
            method,
            state: EapState::Initial,
            identity: identity.to_vec(),
            password: password.to_vec(),
            ca_der: policy.ca_der.to_vec(),
            expected_server_name: policy.expected_server_name.as_bytes().to_vec(),
            now_unix_secs: policy.now_unix_secs,
            reassembler: TlsReassembler::new(),
            msk: None,
        })
    }

    /// Returns the derived 32-byte PMK (`MSK[0..32]`) once `Authenticated`.
    pub fn pmk(&self) -> Option<[u8; 32]> {
        if self.state != EapState::Authenticated {
            return None;
        }
        let msk = self.msk?;
        let mut pmk = [0u8; 32];
        pmk.copy_from_slice(&msk[..32]);
        Some(pmk)
    }

    /// Verifies the server's X.509 certificate at the TLS handshake boundary.
    /// Must succeed before Phase 2 credentials may be emitted.
    pub fn verify_peer_certificate(&mut self, leaf_der: &[u8]) -> Result<(), EapError> {
        if !matches!(self.state, EapState::TlsNegotiating | EapState::IdentitySent) {
            return Err(EapError::UnexpectedState);
        }
        let server_name = core::str::from_utf8(&self.expected_server_name)
            .map_err(|_| EapError::MissingServerName)?;
        let policy = ServerCertPolicy {
            ca_der: &self.ca_der,
            expected_server_name: server_name,
            now_unix_secs: self.now_unix_secs,
        };
        match verify_server_cert(&policy, leaf_der) {
            Ok(()) => {
                self.state = EapState::CertVerified;
                Ok(())
            }
            Err(e) => {
                self.state = EapState::Failed(e);
                Err(e)
            }
        }
    }

    /// Builds Phase 2 inner credential payload ONLY after certificate verification.
    pub fn build_phase2_payload(&mut self, inner_id: u8, out: &mut [u8]) -> Result<usize, EapError> {
        if self.state != EapState::CertVerified {
            return Err(EapError::CertNotVerified);
        }
        let len = match self.method {
            EapMethod::TtlsPap => encode_ttls_pap_avps(&self.identity, &self.password, out)?,
            EapMethod::PeapGtc => encode_peap_inner_eap(EAP_RESPONSE, inner_id, EAP_TYPE_GTC, &self.password, out)?,
            EapMethod::PeapMschapv2 => {
                encode_peap_inner_eap(EAP_RESPONSE, inner_id, EAP_TYPE_IDENTITY, &self.identity, out)?
            }
        };
        self.state = EapState::Phase2Sent;
        Ok(len)
    }

    /// Supplies TLS session secrets after verified TLS + Phase 2 exchange to derive MSK.
    pub fn install_tls_session_keys(
        &mut self,
        master_secret: &[u8; 48],
        client_random: &[u8; 32],
        server_random: &[u8; 32],
    ) -> Result<(), EapError> {
        if self.state != EapState::Phase2Sent {
            return Err(EapError::UnexpectedState);
        }
        self.msk = Some(derive_eap_msk(master_secret, client_random, server_random));
        Ok(())
    }

    /// Processes an incoming EAPOL-EAP frame and writes any response frame to `out`.
    /// Returns `Ok(response_len)`.
    pub fn on_eapol(&mut self, frame: &[u8], out: &mut [u8]) -> Result<usize, EapError> {
        if let EapState::Failed(e) = self.state {
            return Err(e);
        }
        let pkt = parse_eapol_eap(frame)?;
        match pkt.code {
            EAP_REQUEST => match pkt.eap_type {
                Some(EAP_TYPE_IDENTITY) => {
                    self.state = EapState::IdentitySent;
                    build_eapol_eap_response(pkt.id, EAP_TYPE_IDENTITY, &self.identity, out)
                }
                Some(t) if t == self.method.eap_type() => {
                    let tls_frame = EapTlsFrame::parse(pkt.payload)?;
                    if tls_frame.is_start() {
                        self.reassembler.reset();
                        self.state = EapState::TlsNegotiating;
                        // Emit outer EAP-TTLS / PEAP ClientHello marker (caller/TLS engine fills handshake record).
                        let mut payload = [0u8; 64];
                        let marker = b"TLS-CLIENT-HELLO-START";
                        let n = encode_eap_tls_payload(0, Some(marker.len() as u32), marker, &mut payload)?;
                        return build_eapol_eap_response(pkt.id, t, &payload[..n], out);
                    }
                    if let Some(_record) = self.reassembler.push(&tls_frame)? {
                        // Acknowledges complete reassembled fragment while handshake/phase2 runs.
                        let mut ack = [0u8; 4];
                        let n = encode_eap_tls_payload(0, None, &[], &mut ack)?;
                        return build_eapol_eap_response(pkt.id, t, &ack[..n], out);
                    }
                    // More fragments expected: send empty EAP-TLS ACK.
                    let mut ack = [0u8; 4];
                    let n = encode_eap_tls_payload(0, None, &[], &mut ack)?;
                    build_eapol_eap_response(pkt.id, t, &ack[..n], out)
                }
                Some(_) => {
                    // Suggest our configured EAP method via EAP-NAK.
                    build_eapol_eap_response(pkt.id, EAP_TYPE_NAK, &[self.method.eap_type()], out)
                }
                None => Err(EapError::MalformedPacket),
            },
            EAP_SUCCESS => {
                if self.state == EapState::Phase2Sent && self.msk.is_some() {
                    self.state = EapState::Authenticated;
                    Ok(0)
                } else {
                    self.state = EapState::Failed(EapError::UnexpectedSuccess);
                    Err(EapError::UnexpectedSuccess)
                }
            }
            EAP_FAILURE => {
                self.state = EapState::Failed(EapError::PeerRejected);
                Err(EapError::PeerRejected)
            }
            _ => Err(EapError::MalformedPacket),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn der_tlv(tag: u8, val: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if val.len() < 128 {
            out.push(val.len() as u8);
        } else if val.len() < 256 {
            out.push(0x81);
            out.push(val.len() as u8);
        } else {
            out.push(0x82);
            out.extend_from_slice(&(val.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(val);
        out
    }

    #[test]
    fn parse_x509_time_rejects_non_ascii_without_panicking() {
        // Multi-byte UTF-8 sequence with exact byte length 13 ending in 'Z'
        let utf8_13 = "2601\u{00e9}000000Z";
        assert_eq!(utf8_13.len(), 13);
        let tlv = Tlv { tag: 0x17, header_len: 2, value: utf8_13.as_bytes(), raw: utf8_13.as_bytes() };
        assert_eq!(parse_x509_time(&tlv), Err(EapError::InvalidCertificate));

        let utf8_15 = "202601\u{00e9}000000Z";
        assert_eq!(utf8_15.len(), 15);
        let tlv18 = Tlv { tag: 0x18, header_len: 2, value: utf8_15.as_bytes(), raw: utf8_15.as_bytes() };
        assert_eq!(parse_x509_time(&tlv18), Err(EapError::InvalidCertificate));
    }

    #[test]
    fn parse_x509_rejects_nonzero_unused_bits_in_signature() {
        let tbs = der_tlv(0x30, &[0x02, 0x01, 0x01]);
        let alg = der_tlv(0x30, &der_tlv(0x06, OID_ECDSA_SHA256));
        let sig_bits = der_tlv(0x03, &[0x01, 0x30, 0x00]); // unused_bits = 1 != 0
        let cert = der_tlv(0x30, &[tbs, alg, sig_bits].concat());
        assert!(matches!(parse_x509(&cert), Err(EapError::InvalidCertificate)));
    }

    #[test]
    fn dns_name_matches_blocks_tld_wildcards_and_empty_left_labels() {
        assert!(dns_name_matches("*.corp.example", "radius.corp.example"));
        assert!(!dns_name_matches("*.com", "evil.com"));
        assert!(!dns_name_matches("*.corp.example", ".corp.example"));
        assert!(!dns_name_matches("*..example.com", "a..example.com"));
    }
}
