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
use leeloo_keychain::kdbx4::{self, KdbxEntry, KdbxError};
use sha2::{Digest, Sha256};

const UPPER: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ";
const LOWER: &[u8] = b"abcdefghijkmnopqrstuvwxyz";
const DIGITS: &[u8] = b"23456789";
const SYMBOLS: &[u8] = b"!@#$%^&*-_=+?";

pub const KDBX_SIG1: u32 = kdbx4::KDBX_SIG1;
pub const KDBX_SIG2: u32 = kdbx4::KDBX_SIG2;
pub const SEALED_PLACEHOLDER: &str = "[sealed-in-leeloo-keychain]";
pub const DEFAULT_KDF_ITERS: u32 = 600_000;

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

impl VaultEntry {
    pub fn is_sealed_placeholder(&self) -> bool {
        self.password == SEALED_PLACEHOLDER
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VaultError {
    EmptyPassphrase,
    EntropyUnavailable,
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

/// Collects 40 bytes of real CSPRNG entropy (`RDSEED` preferred, `RDRAND` fallback via
/// inline `asm!` on SexOS `x86_64`, or OS `/dev/urandom` on host tests).
/// Never falls back to timers/RDTSC and never uses `_rdrand64_step`; fails closed if unavailable.
pub fn hardware_entropy_40() -> Result<[u8; 40], VaultError> {
    let mut raw = [0u8; 64];
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    unsafe {
        let has_rdseed = core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 18) != 0;
        let has_rdrand = core::arch::x86_64::__cpuid(1).ecx & (1 << 30) != 0;
        if !has_rdseed && !has_rdrand {
            return Err(VaultError::EntropyUnavailable);
        }
        for chunk in raw.chunks_mut(8) {
            let mut ok_word = false;
            let mut word = 0u64;
            for _ in 0..128 {
                let ok: u8;
                if has_rdseed {
                    core::arch::asm!(
                        "rdseed {w}",
                        "setc {ok}",
                        w = out(reg) word,
                        ok = out(reg_byte) ok,
                        options(nomem, nostack),
                    );
                } else {
                    core::arch::asm!(
                        "rdrand {w}",
                        "setc {ok}",
                        w = out(reg) word,
                        ok = out(reg_byte) ok,
                        options(nomem, nostack),
                    );
                }
                if ok != 0 {
                    ok_word = true;
                    break;
                }
                core::ptr::write_volatile(&mut word, 0);
                core::hint::spin_loop();
            }
            if !ok_word {
                leeloo_keychain::wipe(&mut raw);
                return Err(VaultError::EntropyUnavailable);
            }
            chunk.copy_from_slice(&word.to_le_bytes());
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        extern crate std;
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|_| VaultError::EntropyUnavailable)?;
        f.read_exact(&mut raw)
            .map_err(|_| VaultError::EntropyUnavailable)?;
    }
    #[cfg(all(target_os = "none", not(target_arch = "x86_64")))]
    {
        return Err(VaultError::EntropyUnavailable);
    }

    let h1 = Sha256::digest(&raw);
    let mut h2_in = [0u8; 33];
    h2_in[..32].copy_from_slice(&h1);
    h2_in[32] = 0x01;
    let h2 = Sha256::digest(&h2_in);
    let mut out = [0u8; 40];
    out[..32].copy_from_slice(&h1);
    out[32..].copy_from_slice(&h2[..8]);
    leeloo_keychain::wipe(&mut raw);
    leeloo_keychain::wipe(&mut h2_in);
    Ok(out)
}

pub fn generate_password(opts: PasswordOptions) -> Result<String, VaultError> {
    let e = hardware_entropy_40()?;
    Ok(generate_password_with_seed(opts, e[..32].try_into().unwrap()))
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

pub fn generate_passphrase(opts: PassphraseOptions) -> Result<String, VaultError> {
    let e = hardware_entropy_40()?;
    Ok(generate_passphrase_with_seed(opts, e[..32].try_into().unwrap()))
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

#[cfg(test)]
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
    let iters = v.get("iterations").and_then(|x| x.as_u64()).unwrap_or(DEFAULT_KDF_ITERS as u64).clamp(1, 2_000_000) as u32;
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

fn map_kdbx_err(e: KdbxError) -> VaultError {
    match e {
        KdbxError::EmptyPassphrase => VaultError::EmptyPassphrase,
        KdbxError::InvalidFormat => VaultError::InvalidFormat,
        KdbxError::UnsupportedVersion => VaultError::UnsupportedVersion,
        KdbxError::WrongPassphraseOrCorrupt => VaultError::WrongPassphraseOrCorrupt,
    }
}

fn to_kdbx_entries(entries: &[VaultEntry]) -> Vec<KdbxEntry> {
    entries
        .iter()
        .map(|e| {
            let otp = if e.totp_secret.is_empty() {
                String::new()
            } else if let Some(sec) = parse_totp_secret(&e.totp_secret) {
                totp::otpauth_uri(
                    &sec,
                    "Leeloo",
                    if e.username.is_empty() { &e.name } else { &e.username },
                )
            } else {
                e.totp_secret.clone()
            };
            KdbxEntry {
                title: e.name.clone(),
                username: e.username.clone(),
                password: e.password.clone(),
                url: e.sites.clone(),
                notes: e.note.clone(),
                otp,
                kind: e.kind.clone(),
                apps: e.apps.clone(),
            }
        })
        .collect()
}

fn from_kdbx_entries(entries: Vec<KdbxEntry>) -> Vec<VaultEntry> {
    entries
        .into_iter()
        .filter_map(|k| {
            if k.title.is_empty() || k.password.is_empty() {
                return None;
            }
            let sites = {
                let norm = normalize_url_to_host(&k.url);
                if norm.is_empty() { k.title.clone() } else { norm }
            };
            let totp_secret = if k.otp.is_empty() {
                String::new()
            } else {
                parse_totp_secret(&k.otp)
                    .map(|raw| totp::base32(&raw))
                    .unwrap_or_default()
            };
            Some(VaultEntry {
                name: k.title,
                kind: if k.kind.is_empty() { String::from("password") } else { k.kind },
                sites,
                apps: k.apps,
                username: k.username,
                password: k.password,
                totp_secret,
                note: k.notes,
            })
        })
        .collect()
}

/// Exports vault entries as a standard KeePass KDBX 4.1 binary container
/// (AES-256-CBC + GZip + Argon2id + HMAC block stream + ChaCha20 protected inner stream).
pub fn export_kdbx(
    entries: &[VaultEntry],
    passphrase: &str,
    entropy40: [u8; 40],
) -> Result<Vec<u8>, VaultError> {
    let kentries = to_kdbx_entries(entries);
    kdbx4::encode_kdbx4(&kentries, passphrase, entropy40).map_err(map_kdbx_err)
}

/// Imports either standard KDBX 4.x binary container, KeePass 2.x XML, or Encrypted Vault JSON.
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
    kdbx4::decode_kdbx4(data, passphrase)
        .map(from_kdbx_entries)
        .map_err(map_kdbx_err)
}

/// Parses KeePass 2.x XML `<Entry>` blocks cleanly.
pub fn import_kdbx_xml(xml: &str) -> Result<Vec<VaultEntry>, VaultError> {
    kdbx4::decode_xml(xml)
        .map(from_kdbx_entries)
        .map_err(map_kdbx_err)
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
        assert!(enc_json.contains("\"iterations\":600000"));
        assert!(!enc_json.contains("correct-horse-battery-staple"));
        let dec_json = import_vault_auto(enc_json.as_bytes(), "master-pw").unwrap();
        assert_eq!(dec_json, entries);
        assert_eq!(import_vault_auto(enc_json.as_bytes(), "wrong"), Err(VaultError::WrongPassphraseOrCorrupt));

        // Legacy 10_000-iteration export must still import cleanly via envelope parameter.
        let legacy_salt = [0x33u8; 16];
        let legacy_nonce = [0x44u8; 24];
        let legacy_key = pbkdf2_hmac_sha256(b"legacy-pw", &legacy_salt, 10_000);
        let legacy_plain = entries_to_json(&entries);
        let legacy_ct = XChaCha20Poly1305::new((&legacy_key).into())
            .encrypt(XNonce::from_slice(&legacy_nonce), Payload { msg: legacy_plain.as_bytes(), aad: b"sexos.leeloo.vault/v1" })
            .unwrap();
        let legacy_json = format!(
            "{{\"format\":\"sexos.leeloo.vault/v1\",\"kdf\":\"pbkdf2-hmac-sha256\",\"iterations\":10000,\"salt\":{},\"nonce\":{},\"ciphertext\":{}}}",
            json_str(&B64.encode(legacy_salt)),
            json_str(&B64.encode(legacy_nonce)),
            json_str(&B64.encode(&legacy_ct)),
        );
        assert_eq!(import_vault_auto(legacy_json.as_bytes(), "legacy-pw").unwrap(), entries);

        let e1 = hardware_entropy_40().unwrap();
        let e2 = hardware_entropy_40().unwrap();
        assert_ne!(e1, [0u8; 40]);
        assert_ne!(e1, e2);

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
