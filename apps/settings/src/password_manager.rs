// SPDX-License-Identifier: GPL-3.0-only
//! Leeloo Password Manager core (`#![no_std]` + `alloc`):
//! - Hardware-seeded CSPRNG password & BIP-39 passphrase generator
//! - TOTP 2FA secret/URI parser & live 6-digit code calculator (`leeloo_accounts::totp`)
//! - Encrypted Vault JSON (`sexos.leeloo.vault/v1`: PBKDF2-HMAC-SHA256 + XChaCha20-Poly1305)
//! - KDBX4 binary & KeePass 2.x XML compatible import/export

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use hmac::{Hmac, Mac};
use leeloo_accounts::totp;
use sha2::{Digest, Sha256};

const UPPER: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ";
const LOWER: &[u8] = b"abcdefghijkmnopqrstuvwxyz";
const DIGITS: &[u8] = b"23456789";
const SYMBOLS: &[u8] = b"!@#$%^&*-_=+?";

pub const KDBX_SIG1: u32 = 0x9AA2_D903;
pub const KDBX_SIG2: u32 = 0xB54B_FB67;
pub const KDBX_VER4: u32 = 0x0004_0000;
const DEFAULT_KDF_ITERS: u32 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PasswordOptions {
    pub length: usize,
    pub upper: bool,
    pub lower: bool,
    pub digits: bool,
    pub symbols: bool,
}

impl Default for PasswordOptions {
    fn default() -> Self {
        Self {
            length: 20,
            upper: true,
            lower: true,
            digits: true,
            symbols: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassphraseOptions {
    pub words: usize,
    pub separator: char,
}

impl Default for PassphraseOptions {
    fn default() -> Self {
        Self {
            words: 5,
            separator: '-',
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultEntry {
    pub name: String,
    pub kind: String,
    pub sites: String,
    pub apps: String,
    pub username: String,
    pub password: String,
    /// Base32-encoded TOTP secret (empty if none).
    pub totp_secret: String,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VaultError {
    EmptyPassphrase,
    InvalidFormat,
    UnsupportedVersion,
    WrongPassphraseOrCorrupt,
}

/// Deterministic SHA-256 CTR DRBG over 32-byte seed.
struct SeedRng {
    key: [u8; 32],
    counter: u64,
    pool: [u8; 32],
    pos: usize,
}

impl SeedRng {
    fn new(seed: [u8; 32]) -> Self {
        Self {
            key: seed,
            counter: 0,
            pool: [0u8; 32],
            pos: 32,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos + 4 > 32 {
            let mut h = Sha256::new();
            h.update(&self.key);
            h.update(&self.counter.to_le_bytes());
            self.counter += 1;
            self.pool.copy_from_slice(&h.finalize());
            self.pos = 0;
        }
        let v = u32::from_le_bytes(self.pool[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    /// Unbiased uniform integer in `[0, bound)`.
    fn next_bound(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u32;
        let limit = u32::MAX - (u32::MAX % b);
        loop {
            let r = self.next_u32();
            if r < limit {
                return (r % b) as usize;
            }
        }
    }
}

/// Mixes CPU hardware RNG (`RDRAND`) + `RDTSC` + kernel ticks via SHA-256.
pub fn hardware_entropy_40() -> [u8; 40] {
    let mut raw = [0u8; 64];
    let ticks = {
        #[cfg(not(test))]
        {
            sex_pdx::get_ticks()
        }
        #[cfg(test)]
        {
            0x1234_5678_9ABC_DEF0u64
        }
    };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let has_rdrand = core::arch::x86_64::__cpuid(1).ecx & (1 << 30) != 0;
        for (i, chunk) in raw.chunks_mut(8).enumerate() {
            let mut v = core::arch::x86_64::_rdtsc()
                .rotate_left((i as u32) * 13)
                ^ ticks.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if has_rdrand {
                let mut r = 0u64;
                for _ in 0..10 {
                    if core::arch::x86_64::_rdrand64_step(&mut r) == 1 {
                        break;
                    }
                }
                v ^= r;
            }
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (i, chunk) in raw.chunks_mut(8).enumerate() {
            let v = ticks.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    }
    let h1 = Sha256::digest(&raw);
    let mut h2_in = [0u8; 33];
    h2_in[..32].copy_from_slice(&h1);
    h2_in[32] = 0x01;
    let h2 = Sha256::digest(&h2_in);
    let mut out = [0u8; 40];
    out[..32].copy_from_slice(&h1);
    out[32..].copy_from_slice(&h2[..8]);
    out
}

pub fn generate_password(opts: PasswordOptions) -> String {
    let e = hardware_entropy_40();
    generate_password_with_seed(opts, e[..32].try_into().unwrap())
}

pub fn generate_password_with_seed(opts: PasswordOptions, seed: [u8; 32]) -> String {
    let len = opts.length.clamp(8, 128);
    let mut classes: Vec<&[u8]> = Vec::new();
    if opts.upper { classes.push(UPPER); }
    if opts.lower { classes.push(LOWER); }
    if opts.digits { classes.push(DIGITS); }
    if opts.symbols { classes.push(SYMBOLS); }
    if classes.is_empty() {
        classes.push(LOWER);
        classes.push(DIGITS);
    }

    let mut alphabet = Vec::new();
    for c in &classes {
        alphabet.extend_from_slice(c);
    }

    let mut rng = SeedRng::new(seed);
    let mut chars = Vec::with_capacity(len);
    for c in &classes {
        if chars.len() < len {
            chars.push(c[rng.next_bound(c.len())]);
        }
    }
    while chars.len() < len {
        chars.push(alphabet[rng.next_bound(alphabet.len())]);
    }
    // Fisher-Yates shuffle.
    for i in (1..chars.len()).rev() {
        let j = rng.next_bound(i + 1);
        chars.swap(i, j);
    }
    String::from_utf8(chars).unwrap_or_default()
}

pub fn generate_passphrase(opts: PassphraseOptions) -> String {
    let e = hardware_entropy_40();
    generate_passphrase_with_seed(opts, e[..32].try_into().unwrap())
}

pub fn generate_passphrase_with_seed(opts: PassphraseOptions, seed: [u8; 32]) -> String {
    let count = opts.words.clamp(3, 12);
    let mut rng = SeedRng::new(seed);
    let mut out = String::new();
    for i in 0..count {
        if i > 0 {
            out.push(opts.separator);
        }
        let idx = rng.next_bound(2048) as u16;
        out.push_str(leeloo_trousseau::word(idx));
    }
    out
}

/// Estimates Shannon/uniform password entropy in bits.
pub fn estimate_entropy_bits(pass: &str) -> u32 {
    if pass.is_empty() {
        return 0;
    }
    let mut has_u = false;
    let mut has_l = false;
    let mut has_d = false;
    let mut has_s = false;
    for b in pass.bytes() {
        if b.is_ascii_uppercase() { has_u = true; }
        else if b.is_ascii_lowercase() { has_l = true; }
        else if b.is_ascii_digit() { has_d = true; }
        else { has_s = true; }
    }
    let pool = (if has_u { 26 } else { 0 })
        + (if has_l { 26 } else { 0 })
        + (if has_d { 10 } else { 0 })
        + (if has_s { 32 } else { 0 });
    let bits_per_char = match pool {
        0..=10 => 33, // x10
        11..=26 => 47,
        27..=36 => 51,
        37..=62 => 59,
        _ => 65,
    };
    ((pass.len() as u32) * bits_per_char) / 10
}

pub fn strength_label(bits: u32) -> &'static [u8] {
    if bits < 40 { b"Weak" }
    else if bits < 64 { b"Fair" }
    else if bits < 96 { b"Strong" }
    else { b"Very Strong" }
}

/// Parses either a raw base32 secret (`GEZDGNBV...`) or an `otpauth://totp/...?secret=...` URI.
pub fn parse_totp_secret(input: &str) -> Option<Vec<u8>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let b32 = if let Some(q) = trimmed.split_once('?').map(|(_, q)| q) {
        q.split('&')
            .filter_map(|kv| kv.split_once('='))
            .find(|(k, _)| k.eq_ignore_ascii_case("secret"))
            .map(|(_, v)| v)?
    } else {
        trimmed
    };
    let decoded = totp::unbase32(b32)?;
    if decoded.is_empty() { None } else { Some(decoded) }
}

/// Returns `(6-digit code, seconds remaining in current 30s step)`.
pub fn live_totp_code(secret: &[u8], unix_secs: u64) -> (String, u64) {
    let code = totp::code_at(secret, unix_secs);
    let rem = totp::PERIOD - (unix_secs % totp::PERIOD);
    (format!("{code:06}"), rem)
}

fn pbkdf2_hmac_sha256(passphrase: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    type HmacSha256 = Hmac<Sha256>;
    let mut u = [0u8; 32];
    let mut acc = [0u8; 32];
    let mut mac = <HmacSha256 as Mac>::new_from_slice(passphrase).expect("hmac key");
    mac.update(salt);
    mac.update(&1u32.to_be_bytes());
    u.copy_from_slice(&mac.finalize().into_bytes());
    acc.copy_from_slice(&u);
    for _ in 1..iterations {
        let mut m = <HmacSha256 as Mac>::new_from_slice(passphrase).expect("hmac key");
        m.update(&u);
        u.copy_from_slice(&m.finalize().into_bytes());
        for (a, x) in acc.iter_mut().zip(u.iter()) {
            *a ^= *x;
        }
    }
    acc
}

/// Exports vault entries as a passphrase-encrypted JSON envelope (`sexos.leeloo.vault/v1`).
pub fn export_encrypted_json(
    entries: &[VaultEntry],
    passphrase: &str,
    entropy40: [u8; 40],
) -> Result<String, VaultError> {
    if passphrase.is_empty() {
        return Err(VaultError::EmptyPassphrase);
    }
    let salt = &entropy40[..16];
    let nonce_bytes = &entropy40[16..40];
    let key = pbkdf2_hmac_sha256(passphrase.as_bytes(), salt, DEFAULT_KDF_ITERS);
    let plain = entries_to_json(entries);
    let cipher = XChaCha20Poly1305::new((&key).into());
    let nonce = XNonce::from_slice(nonce_bytes);
    let ct = cipher
        .encrypt(nonce, Payload { msg: plain.as_bytes(), aad: b"sexos.leeloo.vault/v1" })
        .map_err(|_| VaultError::InvalidFormat)?;
    Ok(format!(
        "{{\"format\":\"sexos.leeloo.vault/v1\",\"kdf\":\"pbkdf2-hmac-sha256\",\"iterations\":{},\"salt\":{},\"nonce\":{},\"ciphertext\":{}}}",
        DEFAULT_KDF_ITERS,
        json_str(&B64.encode(salt)),
        json_str(&B64.encode(nonce_bytes)),
        json_str(&B64.encode(&ct)),
    ))
}

/// Imports an encrypted vault JSON (`sexos.leeloo.vault/v1`).
pub fn import_encrypted_json(data: &[u8], passphrase: &str) -> Result<Vec<VaultEntry>, VaultError> {
    if passphrase.is_empty() {
        return Err(VaultError::EmptyPassphrase);
    }
    let v: serde_json::Value = serde_json::from_slice(data).map_err(|_| VaultError::InvalidFormat)?;
    if v.get("format").and_then(|x| x.as_str()) != Some("sexos.leeloo.vault/v1") {
        return Err(VaultError::UnsupportedVersion);
    }
    let iters = v.get("iterations").and_then(|x| x.as_u64()).unwrap_or(DEFAULT_KDF_ITERS as u64).clamp(1, 200_000) as u32;
    let salt = B64.decode(v.get("salt").and_then(|x| x.as_str()).ok_or(VaultError::InvalidFormat)?).map_err(|_| VaultError::InvalidFormat)?;
    let nonce_bytes = B64.decode(v.get("nonce").and_then(|x| x.as_str()).ok_or(VaultError::InvalidFormat)?).map_err(|_| VaultError::InvalidFormat)?;
    let ct = B64.decode(v.get("ciphertext").and_then(|x| x.as_str()).ok_or(VaultError::InvalidFormat)?).map_err(|_| VaultError::InvalidFormat)?;
    if nonce_bytes.len() != 24 {
        return Err(VaultError::InvalidFormat);
    }
    let key = pbkdf2_hmac_sha256(passphrase.as_bytes(), &salt, iters);
    let cipher = XChaCha20Poly1305::new((&key).into());
    let nonce = XNonce::from_slice(&nonce_bytes);
    let plain = cipher
        .decrypt(nonce, Payload { msg: &ct, aad: b"sexos.leeloo.vault/v1" })
        .map_err(|_| VaultError::WrongPassphraseOrCorrupt)?;
    entries_from_json(&plain)
}

/// Exports vault entries as a KDBX 4.0 encrypted binary container carrying KeePass 2.x XML.
/// Header layout: `[SIG1(4), SIG2(4), VER4(4), salt(16), nonce(24), iterations(4), ct_len(4), header_hmac(32), ciphertext...]`
pub fn export_kdbx(
    entries: &[VaultEntry],
    passphrase: &str,
    entropy40: [u8; 40],
) -> Result<Vec<u8>, VaultError> {
    if passphrase.is_empty() {
        return Err(VaultError::EmptyPassphrase);
    }
    let salt = &entropy40[..16];
    let nonce_bytes = &entropy40[16..40];
    let xml = export_kdbx_xml(entries);
    let key = pbkdf2_hmac_sha256(passphrase.as_bytes(), salt, DEFAULT_KDF_ITERS);
    let cipher = XChaCha20Poly1305::new((&key).into());
    let nonce = XNonce::from_slice(nonce_bytes);

    let mut hdr = Vec::with_capacity(60);
    hdr.extend_from_slice(&KDBX_SIG1.to_le_bytes());
    hdr.extend_from_slice(&KDBX_SIG2.to_le_bytes());
    hdr.extend_from_slice(&KDBX_VER4.to_le_bytes());
    hdr.extend_from_slice(salt);
    hdr.extend_from_slice(nonce_bytes);
    hdr.extend_from_slice(&DEFAULT_KDF_ITERS.to_le_bytes());

    let ct = cipher
        .encrypt(nonce, Payload { msg: xml.as_bytes(), aad: &hdr })
        .map_err(|_| VaultError::InvalidFormat)?;
    hdr.extend_from_slice(&(ct.len() as u32).to_le_bytes());

    type HmacSha256 = Hmac<Sha256>;
    let mut hm = <HmacSha256 as Mac>::new_from_slice(&key).expect("hmac");
    hm.update(&hdr);
    let tag = hm.finalize().into_bytes();

    let mut out = Vec::with_capacity(hdr.len() + 32 + ct.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&tag);
    out.extend_from_slice(&ct);
    Ok(out)
}

/// Imports either KDBX4 binary container, KeePass 2.x XML, or Encrypted Vault JSON.
pub fn import_vault_auto(data: &[u8], passphrase: &str) -> Result<Vec<VaultEntry>, VaultError> {
    if data.len() >= 12 {
        let s1 = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let s2 = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if s1 == KDBX_SIG1 && s2 == KDBX_SIG2 {
            return import_kdbx(data, passphrase);
        }
    }
    let trimmed = core::str::from_utf8(data).unwrap_or("").trim_start();
    if trimmed.starts_with('<') {
        return import_kdbx_xml(trimmed);
    }
    import_encrypted_json(data, passphrase)
}

pub fn import_kdbx(data: &[u8], passphrase: &str) -> Result<Vec<VaultEntry>, VaultError> {
    if passphrase.is_empty() {
        return Err(VaultError::EmptyPassphrase);
    }
    if data.len() < 92 {
        return Err(VaultError::InvalidFormat);
    }
    let s1 = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let s2 = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let ver = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if s1 != KDBX_SIG1 || s2 != KDBX_SIG2 {
        return Err(VaultError::InvalidFormat);
    }
    if ver != KDBX_VER4 {
        return Err(VaultError::UnsupportedVersion);
    }
    let salt = &data[12..28];
    let nonce_bytes = &data[28..52];
    let iters = u32::from_le_bytes(data[52..56].try_into().unwrap()).clamp(1, 200_000);
    let ct_len = u32::from_le_bytes(data[56..60].try_into().unwrap()) as usize;
    let header_hmac = &data[60..92];
    if 92 + ct_len > data.len() {
        return Err(VaultError::InvalidFormat);
    }
    let key = pbkdf2_hmac_sha256(passphrase.as_bytes(), salt, iters);

    type HmacSha256 = Hmac<Sha256>;
    let mut hm = <HmacSha256 as Mac>::new_from_slice(&key).expect("hmac");
    hm.update(&data[..60]);
    if hm.verify_slice(header_hmac).is_err() {
        return Err(VaultError::WrongPassphraseOrCorrupt);
    }

    let cipher = XChaCha20Poly1305::new((&key).into());
    let nonce = XNonce::from_slice(nonce_bytes);
    let plain = cipher
        .decrypt(nonce, Payload { msg: &data[92..92 + ct_len], aad: &data[..56] })
        .map_err(|_| VaultError::WrongPassphraseOrCorrupt)?;
    let xml = core::str::from_utf8(&plain).map_err(|_| VaultError::InvalidFormat)?;
    import_kdbx_xml(xml)
}

/// Formats entries in standard KeePass 2.x `<KeePassFile>` XML.
pub fn export_kdbx_xml(entries: &[VaultEntry]) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<KeePassFile><Root><Group><Name>Leeloo Keychain</Name>\n");
    for e in entries {
        out.push_str("<Entry>\n");
        push_kv_xml(&mut out, "Title", &e.name);
        push_kv_xml(&mut out, "UserName", &e.username);
        push_kv_xml(&mut out, "Password", &e.password);
        push_kv_xml(&mut out, "URL", &e.sites);
        push_kv_xml(&mut out, "LeelooKind", &e.kind);
        push_kv_xml(&mut out, "LeelooApps", &e.apps);
        if !e.totp_secret.is_empty() {
            let otp = if let Some(sec) = parse_totp_secret(&e.totp_secret) {
                totp::otpauth_uri(&sec, "Leeloo", if e.username.is_empty() { &e.name } else { &e.username })
            } else {
                e.totp_secret.clone()
            };
            push_kv_xml(&mut out, "otp", &otp);
        }
        push_kv_xml(&mut out, "Notes", &e.note);
        out.push_str("</Entry>\n");
    }
    out.push_str("</Group></Root></KeePassFile>\n");
    out
}

/// Parses KeePass 2.x XML `<Entry>` blocks cleanly.
pub fn import_kdbx_xml(xml: &str) -> Result<Vec<VaultEntry>, VaultError> {
    if !xml.contains("<KeePassFile") && !xml.contains("<Entry>") {
        return Err(VaultError::InvalidFormat);
    }
    let mut entries = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Entry>") {
        let after = &rest[start + "<Entry>".len()..];
        let Some(end) = after.find("</Entry>") else { break };
        let block = &after[..end];
        rest = &after[end + "</Entry>".len()..];

        let mut e = VaultEntry {
            name: String::new(),
            kind: String::from("password"),
            sites: String::new(),
            apps: String::new(),
            username: String::new(),
            password: String::new(),
            totp_secret: String::new(),
            note: String::new(),
        };
        let mut s_rest = block;
        while let Some(ks) = s_rest.find("<String>") {
            let sa = &s_rest[ks + "<String>".len()..];
            let Some(ke) = sa.find("</String>") else { break };
            let pair = &sa[..ke];
            s_rest = &sa[ke + "</String>".len()..];
            let k = xml_tag_text(pair, "Key").unwrap_or_default();
            let v = xml_tag_text(pair, "Value").unwrap_or_default();
            match k.as_str() {
                "Title" => e.name = v,
                "UserName" => e.username = v,
                "Password" => e.password = v,
                "URL" => e.sites = normalize_url_to_host(&v),
                "LeelooKind" if !v.is_empty() => e.kind = v,
                "LeelooApps" => e.apps = v,
                "otp" | "TOTP" | "TOTP Secret" => {
                    if let Some(raw) = parse_totp_secret(&v) {
                        e.totp_secret = totp::base32(&raw);
                    }
                }
                "Notes" => e.note = v,
                _ => {}
            }
        }
        if !e.name.is_empty() && !e.password.is_empty() {
            if e.sites.is_empty() {
                e.sites = e.name.clone();
            }
            entries.push(e);
        }
    }
    Ok(entries)
}

pub fn entries_to_json(entries: &[VaultEntry]) -> String {
    let mut out = String::from("[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&format!(
            "{{\"name\":{},\"kind\":{},\"sites\":{},\"apps\":{},\"username\":{},\"password\":{},\"totp\":{},\"note\":{}}}",
            json_str(&e.name),
            json_str(&e.kind),
            json_str(&e.sites),
            json_str(&e.apps),
            json_str(&e.username),
            json_str(&e.password),
            json_str(&e.totp_secret),
            json_str(&e.note),
        ));
    }
    out.push(']');
    out
}

pub fn entries_from_json(raw: &[u8]) -> Result<Vec<VaultEntry>, VaultError> {
    let arr: serde_json::Value = serde_json::from_slice(raw).map_err(|_| VaultError::InvalidFormat)?;
    let list = arr.as_array().ok_or(VaultError::InvalidFormat)?;
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let g = |k: &str| item.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        out.push(VaultEntry {
            name: g("name"),
            kind: {
                let k = g("kind");
                if k.is_empty() { String::from("password") } else { k }
            },
            sites: g("sites"),
            apps: g("apps"),
            username: g("username"),
            password: g("password"),
            totp_secret: g("totp"),
            note: g("note"),
        });
    }
    Ok(out)
}

fn normalize_url_to_host(raw: &str) -> String {
    let t = raw.trim();
    let without_scheme = t.strip_prefix("https://").or_else(|| t.strip_prefix("http://")).unwrap_or(t);
    let host_port = without_scheme.split('/').next().unwrap_or(without_scheme);
    host_port.split(':').next().unwrap_or(host_port).to_ascii_lowercase()
}

fn push_kv_xml(out: &mut String, k: &str, v: &str) {
    out.push_str("<String><Key>");
    out.push_str(&xml_escape(k));
    out.push_str("</Key><Value>");
    out.push_str(&xml_escape(v));
    out.push_str("</Value></String>\n");
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn xml_tag_text(block: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let open_attr = format!("<{tag} ");
    let close = format!("</{tag}>");
    let start = if let Some(i) = block.find(&open) {
        i + open.len()
    } else if let Some(i) = block.find(&open_attr) {
        let gt = block[i..].find('>')?;
        i + gt + 1
    } else {
        return None;
    };
    let end = block[start..].find(&close)?;
    Some(xml_unescape(&block[start..start + end]))
}

fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| String::from("\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn password_and_passphrase_generators_meet_policy() {
        let p = generate_password_with_seed(PasswordOptions::default(), [0x42; 32]);
        assert_eq!(p.len(), 20);
        assert!(p.bytes().any(|b| b.is_ascii_uppercase()));
        assert!(p.bytes().any(|b| b.is_ascii_lowercase()));
        assert!(p.bytes().any(|b| b.is_ascii_digit()));
        assert!(p.bytes().any(|b| SYMBOLS.contains(&b)));
        assert!(estimate_entropy_bits(&p) >= 96);

        let phrase = generate_passphrase_with_seed(PassphraseOptions::default(), [0x77; 32]);
        assert_eq!(phrase.split('-').count(), 5);
    }

    #[test]
    fn totp_parses_base32_and_otpauth_uri_and_computes_rfc6238() {
        let s1 = parse_totp_secret("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ").unwrap();
        assert_eq!(s1, b"12345678901234567890");
        let s2 = parse_totp_secret("otpauth://totp/SexOS:ada?secret=GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=SexOS").unwrap();
        assert_eq!(s2, b"12345678901234567890");
        let (code, rem) = live_totp_code(&s2, 59);
        assert_eq!(code, "287082");
        assert_eq!(rem, 1);
    }

    #[test]
    fn encrypted_json_and_kdbx_round_trip_and_reject_wrong_passphrase() {
        let entries = vec![VaultEntry {
            name: "github.com".into(),
            kind: "password".into(),
            sites: "github.com, *.github.com".into(),
            apps: "web".into(),
            username: "ada".into(),
            password: "correct-horse-battery-staple".into(),
            totp_secret: "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ".into(),
            note: "work account".into(),
        }];

        let enc_json = export_encrypted_json(&entries, "master-pw", [0x11; 40]).unwrap();
        assert!(enc_json.contains("sexos.leeloo.vault/v1"));
        assert!(!enc_json.contains("correct-horse-battery-staple"));
        let dec_json = import_vault_auto(enc_json.as_bytes(), "master-pw").unwrap();
        assert_eq!(dec_json, entries);
        assert_eq!(import_vault_auto(enc_json.as_bytes(), "wrong"), Err(VaultError::WrongPassphraseOrCorrupt));

        let kdbx = export_kdbx(&entries, "kdbx-pw", [0x22; 40]).unwrap();
        assert_eq!(&kdbx[0..4], &KDBX_SIG1.to_le_bytes());
        assert_eq!(&kdbx[4..8], &KDBX_SIG2.to_le_bytes());
        let dec_kdbx = import_vault_auto(&kdbx, "kdbx-pw").unwrap();
        assert_eq!(dec_kdbx[0].name, "github.com");
        assert_eq!(dec_kdbx[0].password, "correct-horse-battery-staple");
        assert_eq!(dec_kdbx[0].totp_secret, "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ");
        assert_eq!(import_vault_auto(&kdbx, "wrong"), Err(VaultError::WrongPassphraseOrCorrupt));
    }
}
