// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One account and its text form.
//!
//! ```text
//! leeloo-account 1
//! id 9f2c...                      16 bytes, hex: the passkey user handle, never shown
//! handle andreas
//! name Andreas Xirtus
//! role keyholder
//! picture /system/accounts/9f2c....png
//! email andreas@example.org verified
//! password argon2id$m=2048,t=4,p=1$<salt>$<hash>
//! totp <base32 secret> <last step>
//! recovery <sha256 hex>           one line per unused code
//! passkey <b64url id> <cose b64url> <count> <flags> <added> <name...>
//! passport https://passport.xirtus.com <principal>
//! created 1795900000
//! ```
//!
//! Unknown lines are kept as they are, so an older system does not lose what a newer one
//! wrote. Text values are percent-escaped where they would break a line.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};
use leeloo_wink::cbor::Value;
use leeloo_wink::webauthn::{Passkey, PublicKey};

use crate::totp;

const MAGIC: &str = "leeloo-account 1";
const MAX_RECORD_BYTES: usize = 64 * 1024;
const MAX_LINE_BYTES: usize = 4096;
const MAX_DEVICES: usize = 64;
const MAX_RECOVERY: usize = 64;
const MAX_OTHER: usize = 128;
const MAX_CREDENTIAL_ID_LEN: usize = 1024;
const MAX_COSE_LEN: usize = 4096;
const MAX_FIELD_LEN: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Approves scoped, expiring grants for system changes (grafting programs, system
    /// settings, adding accounts) with a passkey. There is no root.
    Keyholder,
    /// An everyday account with its own home.
    Person,
    /// A session that keeps nothing.
    Guest,
}

/// A phone or security key that can sign in to this account.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    pub passkey: Passkey,
    /// What the person called it ("Andreas's iPhone").
    pub name: String,
    pub added: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Account {
    pub id: [u8; 16],
    pub handle: String,
    pub name: String,
    pub role: Role,
    pub picture: Option<String>,
    pub email: Option<String>,
    pub email_verified: bool,
    /// The Argon2id text from `sex_config::secret`; None = no password (phone only).
    pub password: Option<String>,
    /// The authenticator-app secret and the last step accepted.
    pub totp: Option<(Vec<u8>, u64)>,
    pub recovery: Vec<[u8; 32]>,
    pub devices: Vec<Device>,
    /// The Leeloo Passport this account is joined to, and its account there.
    pub passport: Option<(String, String)>,
    pub created: u64,
    other: Vec<String>,
}

struct RedactedList(usize);

impl fmt::Debug for RedactedList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[<redacted>; {}]", self.0)
    }
}

impl fmt::Debug for Account {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let password = self.password.as_ref().map(|_| "<redacted>");
        let totp = self.totp.as_ref().map(|(_, step)| ("<redacted>", *step));
        f.debug_struct("Account")
            .field("id", &self.id)
            .field("handle", &self.handle)
            .field("name", &self.name)
            .field("role", &self.role)
            .field("picture", &self.picture)
            .field("email", &self.email)
            .field("email_verified", &self.email_verified)
            .field("password", &password)
            .field("totp", &totp)
            .field("recovery", &RedactedList(self.recovery.len()))
            .field("devices", &self.devices)
            .field("passport", &self.passport)
            .field("created", &self.created)
            .field("other", &self.other)
            .finish()
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        self.wipe_secrets();
        if let Some((ref mut secret, _)) = self.totp {
            secret.clear();
        }
        if let Some(ref mut pw) = self.password {
            pw.clear();
        }
        self.recovery.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Invalid {
    Handle,
    Name,
    Email,
    Format,
}

/// Short names: 1 to 32 of a-z, 0-9, `.`, `_`, `-`, starting with a letter.
pub fn valid_handle(h: &str) -> bool {
    (1..=32).contains(&h.len())
        && h.as_bytes()[0].is_ascii_lowercase()
        && h.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"._-".contains(&c))
}

fn has_forbidden_char(s: &str) -> bool {
    s.chars().any(|c| c.is_control() || (c.is_whitespace() && c != ' '))
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name == name.trim()
        && name.chars().count() <= 64
        && !has_forbidden_char(name)
}

fn valid_email(e: &str) -> bool {
    let Some((local, domain)) = e.split_once('@') else { return false };
    !local.is_empty()
        && local.len() <= 64
        && !domain.is_empty()
        && !domain.contains('@')
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains("..")
        && e.len() <= 254
        && !e.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn valid_password(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= MAX_FIELD_LEN
        && !p.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn valid_picture(p: &str) -> bool {
    !p.is_empty() && p.len() <= MAX_FIELD_LEN && !has_forbidden_char(p)
}

fn valid_passport_part(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= MAX_FIELD_LEN
        && !p.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn valid_device_name(name: &str) -> bool {
    name.chars().count() <= 128 && !has_forbidden_char(name)
}

fn valid_other_line(key: &str, line: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        && !has_forbidden_char(line)
}

impl Account {
    fn wipe_secrets(&mut self) {
        if let Some((ref mut secret, ref mut step)) = self.totp {
            crate::wipe_bytes(secret);
            crate::wipe_u64(step);
        }
        if let Some(ref mut pw) = self.password {
            crate::wipe_string_in_place(pw);
        }
        for r in &mut self.recovery {
            crate::wipe_bytes(r);
        }
    }

    /// A new account. `id` must be random.
    pub fn new(id: [u8; 16], handle: &str, name: &str, role: Role, now: u64) -> Result<Account, Invalid> {
        if !valid_handle(handle) { return Err(Invalid::Handle) }
        let name = name.trim();
        if !valid_name(name) { return Err(Invalid::Name) }
        Ok(Account {
            id, handle: handle.into(), name: name.into(), role, picture: None, email: None, email_verified: false,
            password: None, totp: None, recovery: Vec::new(), devices: Vec::new(), passport: None, created: now, other: Vec::new(),
        })
    }

    /// The first account on a system that had only the old single lock password: it keeps
    /// that password and becomes a Keyholder, so nobody is locked out by the upgrade.
    pub fn migrate(id: [u8; 16], handle: &str, name: &str, legacy_password: Option<&str>, now: u64) -> Result<Account, Invalid> {
        let mut a = Account::new(id, handle, name, Role::Keyholder, now)?;
        if let Some(p) = legacy_password {
            let trimmed = p.trim_end();
            if !valid_password(trimmed) { return Err(Invalid::Format) }
            a.password = Some(trimmed.to_string());
        }
        Ok(a)
    }

    pub fn set_email(&mut self, email: &str) -> Result<(), Invalid> {
        if !valid_email(email) { return Err(Invalid::Email) }
        if self.email.as_deref() != Some(email) { self.email_verified = false }
        self.email = Some(email.into());
        Ok(())
    }

    pub fn passkeys(&self) -> Vec<Passkey> { self.devices.iter().map(|d| d.passkey.clone()).collect() }

    pub fn encode(&self) -> String {
        let mut s = String::from(MAGIC);
        s.push('\n');
        let _ = writeln!(s, "id {}", hex(&self.id));
        let _ = writeln!(s, "handle {}", esc(&self.handle));
        let _ = writeln!(s, "name {}", esc(&self.name));
        let _ = writeln!(s, "role {}", match self.role { Role::Keyholder => "keyholder", Role::Person => "person", Role::Guest => "guest" });
        if let Some(p) = &self.picture { let _ = writeln!(s, "picture {}", esc(p)); }
        if let Some(e) = &self.email { let _ = writeln!(s, "email {}{}", esc(e), if self.email_verified { " verified" } else { "" }); }
        if let Some(p) = &self.password { let _ = writeln!(s, "password {}", esc(p)); }
        if let Some((secret, step)) = &self.totp {
            let mut b32 = totp::base32(secret);
            let _ = writeln!(s, "totp {} {}", b32, step);
            crate::wipe_string(&mut b32);
        }
        for r in &self.recovery { let _ = writeln!(s, "recovery {}", hex(r)); }
        for d in &self.devices {
            let p = &d.passkey;
            let flags = (p.backed_up as u8) | (p.prf as u8) << 1;
            let _ = writeln!(s, "passkey {} {} {} {} {} {}", b64(&p.credential_id), b64(&p.public_key.to_cose().encode()), p.sign_count, flags, d.added, esc(&d.name));
        }
        if let Some((url, who)) = &self.passport { let _ = writeln!(s, "passport {} {}", esc(url), esc(who)); }
        let _ = writeln!(s, "created {}", self.created);
        for o in &self.other { s.push_str(o); s.push('\n'); }
        s
    }

    pub fn parse(text: &str) -> Result<Account, Invalid> {
        if text.len() > MAX_RECORD_BYTES { return Err(Invalid::Format) }
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) { return Err(Invalid::Format) }
        let mut a = Account::new([0; 16], "x", "x", Role::Person, 0)?;
        let (mut have_id, mut have_handle, mut have_name) = (false, false, false);
        let (mut have_role, mut have_picture, mut have_email) = (false, false, false);
        let (mut have_password, mut have_totp, mut have_passport, mut have_created) = (false, false, false, false);
        for line in lines.filter(|l| !l.is_empty()) {
            if line.len() > MAX_LINE_BYTES || line.chars().any(char::is_control) {
                return Err(Invalid::Format);
            }
            let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
            let mut f = rest.split(' ');
            let bad = || Invalid::Format;
            match key {
                "id" => {
                    if have_id { return Err(bad()) }
                    a.id = unhex_fixed(rest).ok_or_else(bad)?;
                    have_id = true;
                }
                "handle" => {
                    if have_handle { return Err(bad()) }
                    if !valid_handle(rest) { return Err(Invalid::Handle) }
                    a.handle = rest.into();
                    have_handle = true;
                }
                "name" => {
                    if have_name { return Err(bad()) }
                    let name = unesc(rest).ok_or_else(bad)?;
                    if !valid_name(&name) { return Err(Invalid::Name) }
                    a.name = name;
                    have_name = true;
                }
                "role" => {
                    if have_role { return Err(bad()) }
                    a.role = match rest {
                        "keyholder" => Role::Keyholder,
                        "person" => Role::Person,
                        "guest" => Role::Guest,
                        _ => return Err(bad()),
                    };
                    have_role = true;
                }
                "picture" => {
                    if have_picture || rest.is_empty() || rest.contains(' ') { return Err(bad()) }
                    let pic = unesc(rest).ok_or_else(bad)?;
                    if !valid_picture(&pic) { return Err(bad()) }
                    a.picture = Some(pic);
                    have_picture = true;
                }
                "email" => {
                    if have_email || rest.is_empty() { return Err(bad()) }
                    let email = unesc(f.next().ok_or_else(bad)?).ok_or_else(bad)?;
                    if !valid_email(&email) { return Err(Invalid::Email) }
                    let verified = match f.next() {
                        None => false,
                        Some("verified") if f.next().is_none() => true,
                        Some(_) => return Err(bad()),
                    };
                    a.email = Some(email);
                    a.email_verified = verified;
                    have_email = true;
                }
                "password" => {
                    if have_password || rest.is_empty() || rest.contains(' ') { return Err(bad()) }
                    let mut pw = unesc(rest).ok_or_else(bad)?;
                    if !valid_password(&pw) {
                        crate::wipe_string(&mut pw);
                        return Err(bad());
                    }
                    a.password = Some(pw);
                    have_password = true;
                }
                "totp" => {
                    if have_totp { return Err(bad()) }
                    let raw_secret = f.next().ok_or_else(bad)?;
                    let step = f.next().and_then(parse_u64).ok_or_else(bad)?;
                    if f.next().is_some() { return Err(bad()) }
                    let mut secret = totp::unbase32(raw_secret).ok_or_else(bad)?;
                    if secret.is_empty() || secret.len() > totp::MAX_SECRET_LEN {
                        crate::wipe_bytes(&mut secret);
                        return Err(bad());
                    }
                    a.totp = Some((secret, step));
                    have_totp = true;
                }
                "recovery" => {
                    if a.recovery.len() >= MAX_RECOVERY { return Err(bad()) }
                    a.recovery.push(unhex_fixed(rest).ok_or_else(bad)?);
                }
                "passkey" => {
                    if a.devices.len() >= MAX_DEVICES { return Err(bad()) }
                    let id = unb64(f.next().ok_or_else(bad)?, MAX_CREDENTIAL_ID_LEN).ok_or_else(bad)?;
                    if id.is_empty() { return Err(bad()) }
                    let cose = unb64(f.next().ok_or_else(bad)?, MAX_COSE_LEN).ok_or_else(bad)?;
                    if cose.is_empty() { return Err(bad()) }
                    let public_key = PublicKey::from_cose(&Value::decode(&cose).map_err(|_| bad())?).map_err(|_| bad())?;
                    let sign_count = f.next().and_then(parse_u32).ok_or_else(bad)?;
                    let flags = f.next().and_then(parse_u8).ok_or_else(bad)?;
                    let added = f.next().and_then(parse_u64).ok_or_else(bad)?;
                    let name = unesc(f.next().ok_or_else(bad)?).ok_or_else(bad)?;
                    if f.next().is_some() || !valid_device_name(&name) { return Err(bad()) }
                    a.devices.push(Device {
                        passkey: Passkey { credential_id: id, public_key, sign_count, backed_up: flags & 1 != 0, prf: flags & 2 != 0 },
                        name, added,
                    });
                }
                "passport" => {
                    if have_passport { return Err(bad()) }
                    let url = unesc(f.next().ok_or_else(bad)?).ok_or_else(bad)?;
                    let who = unesc(f.next().ok_or_else(bad)?).ok_or_else(bad)?;
                    if f.next().is_some() || !valid_passport_part(&url) || !valid_passport_part(&who) {
                        return Err(bad());
                    }
                    a.passport = Some((url, who));
                    have_passport = true;
                }
                "created" => {
                    if have_created { return Err(bad()) }
                    a.created = parse_u64(rest).ok_or_else(bad)?;
                    have_created = true;
                }
                _ => {
                    if a.other.len() >= MAX_OTHER || !valid_other_line(key, line) {
                        return Err(bad());
                    }
                    a.other.push(line.into());
                }
            }
        }
        if !(have_id && have_handle && have_name) { return Err(Invalid::Format) }
        Ok(a)
    }
}

fn parse_u64(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) { return None }
    s.parse().ok()
}

fn parse_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) { return None }
    s.parse().ok()
}

fn parse_u8(s: &str) -> Option<u8> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) { return None }
    s.parse().ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len().saturating_mul(2));
    for x in b { let _ = write!(s, "{x:02x}"); }
    s
}

fn unhex_fixed<const N: usize>(t: &str) -> Option<[u8; N]> {
    let bytes = t.as_bytes();
    if bytes.len() != N * 2 { return None }
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() / 3).saturating_mul(4).saturating_add(4));
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..c.len() + 1 { out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char) }
    }
    out
}

fn unb64(t: &str, max_decoded: usize) -> Option<Vec<u8>> {
    let rem = t.len() % 4;
    let extra = match rem {
        0 => 0,
        2 => 1,
        3 => 2,
        _ => return None,
    };
    let decoded_len = (t.len() / 4).checked_mul(3)?.checked_add(extra)?;
    if decoded_len > max_decoded { return None }
    let mut out = Vec::with_capacity(decoded_len);
    let (mut buf, mut bits) = (0u32, 0u32);
    for c in t.bytes() {
        buf = buf << 6 | B64.iter().position(|&a| a == c)? as u32;
        bits += 6;
        if bits >= 8 { bits -= 8; out.push((buf >> bits) as u8) }
    }
    if bits > 0 && (buf & ((1u32 << bits) - 1)) != 0 { return None }
    Some(out)
}

/// Escapes `%`, whitespace and control characters, so a value is one field on one line.
fn esc(t: &str) -> String {
    let mut s = String::with_capacity(t.len());
    for ch in t.chars() {
        if ch == '%' || ch.is_whitespace() || ch.is_control() {
            let mut b = [0; 4];
            for x in ch.encode_utf8(&mut b).bytes() { let _ = write!(s, "%{x:02X}"); }
        } else { s.push(ch) }
    }
    s
}

fn unesc(t: &str) -> Option<String> {
    let b = t.as_bytes();
    if b.len() > MAX_LINE_BYTES { return None }
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hi = hex_nibble(*b.get(i + 1)?)?;
            let lo = hex_nibble(*b.get(i + 2)?)?;
            out.push((hi << 4) | lo);
            i += 3;
        } else { out.push(b[i]); i += 1 }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use leeloo_wink::webauthn::PublicKey;

    #[test]
    fn round_trips_every_field() {
        let mut a = Account::new([0xAB; 16], "andreas", "Andreas Xirtus 100% ✓", Role::Keyholder, 1_795_900_000).unwrap();
        a.picture = Some("/system/accounts/ab.png".into());
        a.set_email("andreas@example.org").unwrap();
        a.email_verified = true;
        a.password = Some("argon2id$m=2048,t=4,p=1$00$11".into());
        a.totp = Some((b"12345678901234567890".to_vec(), 42));
        a.recovery.push([7; 32]);
        a.devices.push(Device {
            passkey: Passkey { credential_id: alloc::vec![1, 2, 3, 250], public_key: PublicKey::Ed25519([9; 32]), sign_count: 5, backed_up: true, prf: true },
            name: "Andreas's iPhone".into(),
            added: 1_795_900_100,
        });
        a.passport = Some(("https://passport.xirtus.com".into(), "principal-1".into()));
        let text = a.encode();
        assert!(text.contains("name Andreas%20Xirtus%20100%25%20✓\n"), "{text}");
        let b = Account::parse(&text).unwrap();
        assert_eq!(a, b);
        // Lines from a newer version survive a read and write.
        let newer = text.clone() + "fingerprint 1 2 3\n";
        assert!(Account::parse(&newer).unwrap().encode().ends_with("fingerprint 1 2 3\n"));
    }

    #[test]
    fn migration_keeps_the_old_password_and_makes_a_keyholder() {
        let a = Account::migrate([1; 16], "andreas", "Andreas", Some("argon2id$m=2048,t=4,p=1$aa$bb\n"), 0).unwrap();
        assert_eq!(a.role, Role::Keyholder);
        assert_eq!(a.password.as_deref(), Some("argon2id$m=2048,t=4,p=1$aa$bb"));
    }

    #[test]
    fn refuses_bad_names_and_records() {
        assert_eq!(Account::new([0; 16], "Andreas", "A", Role::Keyholder, 0).unwrap_err(), Invalid::Handle);
        assert_eq!(Account::new([0; 16], "9lives", "A", Role::Keyholder, 0).unwrap_err(), Invalid::Handle);
        assert_eq!(Account::new([0; 16], "ok", "  ", Role::Keyholder, 0).unwrap_err(), Invalid::Name);
        let mut a = Account::new([0; 16], "ok", "Ok", Role::Person, 0).unwrap();
        assert_eq!(a.set_email("no-at-sign"), Err(Invalid::Email));
        assert_eq!(a.set_email("a@b@c.org"), Err(Invalid::Email));
        assert_eq!(a.set_email("a@b..org"), Err(Invalid::Email));
        assert!(Account::parse("leeloo-account 1\nhandle x\nname X\n").is_err(), "no id");
        assert!(Account::parse("something else\n").is_err());
    }

    fn base_record() -> String {
        String::from(
            "leeloo-account 1\n\
             id 0102030405060708090a0b0c0d0e0f10\n\
             handle alice\n\
             name Alice\n\
             role person\n\
             created 1795900000\n",
        )
    }

    #[test]
    fn parse_enforces_email_name_and_totp_invariants() {
        // Invalid emails rejected in parse() with Invalid::Email.
        for bad_email in ["not-an-email", "a@b@c.com", "a@b..com", "a@.com", "a@b.", "a@b.c%0Arole%20keyholder"] {
            let rec = alloc::format!("{}email {}\n", base_record(), bad_email);
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Email, "email={bad_email}");
        }
        // Empty email or trailing garbage rejected with Invalid::Format.
        for bad_line in ["email\n", "email \n", "email a@b.co bogus\n", "email a@b.co verified extra\n"] {
            let rec = alloc::format!("{}{}", base_record(), bad_line);
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Format, "line={bad_line:?}");
        }

        // Invalid names rejected in parse() with Invalid::Name.
        let long_name = "a".repeat(65);
        for bad_name in ["", "%20%20", "%20Alice", "Alice%20", "Alice%00", "Alice%0Arole%20keyholder", &long_name] {
            let rec = alloc::format!(
                "leeloo-account 1\nid 0102030405060708090a0b0c0d0e0f10\nhandle alice\nname {}\n",
                bad_name
            );
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Name, "name={bad_name}");
        }

        // Empty / malformed / oversized / extra-token TOTP rejected in parse().
        let huge_b32 = totp::base32(&alloc::vec![0x55; totp::MAX_SECRET_LEN + 1]);
        for bad_totp in [
            "totp  0\n".to_string(),
            "totp ==== 0\n".to_string(),
            "totp A 0\n".to_string(),
            "totp AB 0\n".to_string(),
            "totp NOT!B32 0\n".to_string(),
            "totp GEZDGNBV 0 extra\n".to_string(),
            "totp GEZDGNBV +5\n".to_string(),
            alloc::format!("totp {} 0\n", huge_b32),
        ] {
            let rec = alloc::format!("{}{}", base_record(), bad_totp);
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Format, "totp={bad_totp:?}");
        }

        // Valid TOTP + email round-trip still passes.
        let good = alloc::format!(
            "{}email alice@example.org verified\ntotp GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ 7\n",
            base_record()
        );
        let parsed = Account::parse(&good).unwrap();
        assert_eq!(parsed.email.as_deref(), Some("alice@example.org"));
        assert!(parsed.email_verified);
        assert_eq!(parsed.totp, Some((b"12345678901234567890".to_vec(), 7)));
    }

    #[test]
    fn parse_and_encode_block_injection_duplicates_and_overflow_bounds() {
        // Control / newline smuggling across fields.
        for injected in [
            "picture /a.png%0Arole%20keyholder\n",
            "picture \n",
            "password \n",
            "password a b\n",
            "password argon2id$a$b%0Arole%20keyholder\n",
            "passport https://x.com%0Arole%20keyholder user\n",
            "passport https://x.com user extra\n",
            "role person\n", // duplicate singleton
            "created 999\n", // duplicate singleton
            "id 11111111111111111111111111111111\n", // duplicate singleton
            "extra line\rwith bare cr\n",
            " leading-space-key val\n",
        ] {
            let rec = alloc::format!("{}{}", base_record(), injected);
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Format, "injected={injected:?}");
        }

        // `+` sign rejected in hex, percent-escape, and numeric fields.
        assert_eq!(
            Account::parse("leeloo-account 1\nid +102030405060708090a0b0c0d0e0f10\nhandle a\nname A\n").unwrap_err(),
            Invalid::Format
        );
        assert_eq!(
            Account::parse("leeloo-account 1\nid 0102030405060708090a0b0c0d0e0f10\nhandle a\nname A%+a\n").unwrap_err(),
            Invalid::Format
        );
        assert_eq!(
            Account::parse(&alloc::format!("{}created +1\n", base_record().replace("created 1795900000\n", ""))).unwrap_err(),
            Invalid::Format
        );

        // Mutated public fields cannot inject new lines during encode(), and re-parse rejects them.
        let mut poisoned = Account::new([1; 16], "alice", "Alice", Role::Person, 1).unwrap();
        poisoned.handle = "alice\nrole keyholder".into();
        let encoded = poisoned.encode();
        assert!(!encoded.contains("\nrole keyholder\n"), "handle injected a role line: {encoded}");
        assert_eq!(Account::parse(&encoded).unwrap_err(), Invalid::Handle);

        let mut poisoned_pw = Account::new([1; 16], "alice", "Alice", Role::Person, 1).unwrap();
        poisoned_pw.password = Some("argon2id$a$b\nrole keyholder".into());
        let encoded_pw = poisoned_pw.encode();
        assert!(!encoded_pw.contains("\nrole keyholder\n"), "password injected a role line: {encoded_pw}");
        assert_eq!(Account::parse(&encoded_pw).unwrap_err(), Invalid::Format);

        // migrate() rejects embedded newline / empty legacy password.
        assert_eq!(
            Account::migrate([1; 16], "alice", "Alice", Some("argon2id$a$b\nrole keyholder\n"), 0).unwrap_err(),
            Invalid::Format
        );
        assert_eq!(
            Account::migrate([1; 16], "alice", "Alice", Some("   \n"), 0).unwrap_err(),
            Invalid::Format
        );

        // Collection bounds enforced (recovery > MAX_RECOVERY).
        let mut many_recovery = base_record();
        for i in 0..=MAX_RECOVERY {
            let _ = writeln!(many_recovery, "recovery {:064x}", i);
        }
        assert_eq!(Account::parse(&many_recovery).unwrap_err(), Invalid::Format);

        // Record size bound enforced (> MAX_RECORD_BYTES).
        let oversized = alloc::format!("{}{}\n", base_record(), "x".repeat(MAX_RECORD_BYTES));
        assert_eq!(Account::parse(&oversized).unwrap_err(), Invalid::Format);

        // Passkey line rejects empty credential_id, malformed base64url, trailing tokens, and newline-smuggled device name.
        let valid_cose = b64(&PublicKey::Ed25519([9; 32]).to_cose().encode());
        for bad_pk in [
            alloc::format!("passkey  {} 0 0 0 Phone\n", valid_cose),
            alloc::format!("passkey A {} 0 0 0 Phone\n", valid_cose),
            alloc::format!("passkey AB {} 0 0 0 Phone\n", valid_cose),
            alloc::format!("passkey AQID {} 0 0 0 Phone%0Arole%20keyholder\n", valid_cose),
            alloc::format!("passkey AQID {} 0 0 0 Phone extra\n", valid_cose),
        ] {
            let rec = alloc::format!("{}{}", base_record(), bad_pk);
            assert_eq!(Account::parse(&rec).unwrap_err(), Invalid::Format, "passkey={bad_pk:?}");
        }

        // Unicode line separator U+2028 rejected in name.
        let rec_ls = alloc::format!(
            "leeloo-account 1\nid 0102030405060708090a0b0c0d0e0f10\nhandle alice\nname Alice%E2%80%A8Bob\n"
        );
        assert_eq!(Account::parse(&rec_ls).unwrap_err(), Invalid::Name);
    }

    #[test]
    fn debug_redacts_secrets_and_wipe_zeroizes_in_place() {
        let mut a = Account::new([0x42; 16], "andreas", "Andreas", Role::Keyholder, 100).unwrap();
        a.password = Some("argon2id$m=2048,t=4,p=1$deadbeef$cafebabe".into());
        a.totp = Some((b"TOPSECRET_TOTP_20B!!".to_vec(), 99));
        a.recovery.push([0xA5; 32]);

        let dbg = alloc::format!("{a:?}");
        assert!(dbg.contains("<redacted>"), "{dbg}");
        assert!(dbg.contains("andreas"), "{dbg}");
        assert!(!dbg.contains("argon2id"), "password leaked in Debug: {dbg}");
        assert!(!dbg.contains("deadbeef"), "salt leaked in Debug: {dbg}");
        assert!(!dbg.contains("cafebabe"), "hash leaked in Debug: {dbg}");
        assert!(!dbg.contains("TOPSECRET"), "totp text leaked in Debug: {dbg}");
        assert!(!dbg.contains("84, 79, 80"), "totp bytes leaked in Debug: {dbg}");
        assert!(!dbg.contains("165, 165"), "recovery hash leaked in Debug: {dbg}");

        // Verify volatile wipe routine (called by Drop) zeroes every secret byte in place.
        a.wipe_secrets();
        assert!(a.totp.as_ref().unwrap().0.iter().all(|&b| b == 0));
        assert_eq!(a.totp.as_ref().unwrap().1, 0);
        assert!(a.password.as_ref().unwrap().as_bytes().iter().all(|&b| b == 0));
        assert!(a.recovery[0].iter().all(|&b| b == 0));
    }
}
