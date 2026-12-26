// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! 2-step codes from an authenticator app: TOTP (RFC 6238) with SHA-1, 6 digits and 30
//! seconds, the settings every authenticator app understands.

use alloc::string::String;
use alloc::vec::Vec;
use hmac::{Hmac, Mac};
use sha1::Sha1;

pub const DIGITS: u32 = 6;
pub const PERIOD: u64 = 30;
/// A code from the step before or after also counts (phone clock drift, slow typing).
pub const WINDOW: u64 = 1;
/// Maximum persisted TOTP shared secret length in bytes.
pub const MAX_SECRET_LEN: usize = 128;

pub fn hotp(secret: &[u8], counter: u64) -> u32 {
    let mut m = <Hmac<Sha1> as Mac>::new_from_slice(secret).expect("any key length");
    m.update(&counter.to_be_bytes());
    let mut h = m.finalize().into_bytes();
    let o = (h[19] & 0x0F) as usize;
    let bin = u32::from_be_bytes([h[o] & 0x7F, h[o + 1], h[o + 2], h[o + 3]]);
    crate::wipe_bytes(&mut h);
    bin % 10u32.pow(DIGITS)
}

pub fn code_at(secret: &[u8], unix: u64) -> u32 { hotp(secret, unix / PERIOD) }

/// Checks `code` at time `unix`. `last_step` is the step of the last code accepted for
/// this account: a code is good once, so a code seen over a shoulder cannot be reused.
/// Returns the step to remember.
pub fn verify(secret: &[u8], code: &str, unix: u64, last_step: u64) -> Option<u64> {
    if secret.is_empty() { return None }
    let code = code.trim();
    if code.len() != DIGITS as usize || !code.bytes().all(|c| c.is_ascii_digit()) { return None }
    let want: u32 = code.parse().ok()?;
    let now = unix / PERIOD;
    let mut matched_step = 0u64;
    let mut matched = 0u8;
    for step in now.saturating_sub(WINDOW)..=now.saturating_add(WINDOW) {
        // Evaluate every candidate in constant time so timing does not say which step matched.
        let eq = crate::ct_eq_u32(hotp(secret, step), want);
        let fresh = u8::from(step > last_step);
        let take = eq & fresh & (1u8 ^ matched);
        let mask = (take as u64).wrapping_neg();
        matched_step = (matched_step & !mask) | (step & mask);
        matched |= take;
    }
    if core::hint::black_box(matched) != 0 { Some(matched_step) } else { None }
}

const B32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

pub fn base32(bytes: &[u8]) -> String {
    let cap = (bytes.len() / 5).saturating_mul(8).saturating_add(8).min(256);
    let mut out = String::with_capacity(cap);
    let (mut buf, mut bits) = (0u32, 0);
    for &b in bytes {
        buf = buf << 8 | b as u32;
        bits += 8;
        while bits >= 5 { bits -= 5; out.push(B32[(buf >> bits & 31) as usize] as char) }
    }
    if bits > 0 { out.push(B32[(buf << (5 - bits) & 31) as usize] as char) }
    out
}

pub fn unbase32(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((text.len() / 8).saturating_mul(5).min(256));
    let (mut buf, mut bits) = (0u32, 0u32);
    let (mut digits, mut pads) = (0usize, 0usize);
    for c in text.bytes() {
        if matches!(c, b' ' | b'-') { continue }
        if c == b'=' {
            pads += 1;
            continue;
        }
        if pads > 0 {
            crate::wipe_bytes(&mut out);
            return None;
        }
        let Some(v) = B32.iter().position(|&a| a == c.to_ascii_uppercase()) else {
            crate::wipe_bytes(&mut out);
            return None;
        };
        buf = buf << 5 | v as u32;
        bits += 5;
        digits += 1;
        if bits >= 8 { bits -= 8; out.push((buf >> bits) as u8) }
    }
    let bad_len = matches!(digits % 8, 1 | 3 | 6);
    let bad_pad = pads > 0 && (digits == 0 || digits % 8 == 0 || (digits + pads) % 8 != 0);
    let bad_trail = bits > 0 && (buf & ((1u32 << bits) - 1)) != 0;
    if bad_len || bad_pad || bad_trail {
        crate::wipe_bytes(&mut out);
        return None;
    }
    Some(out)
}

/// The `otpauth://` text an authenticator app reads from a QR code when 2-step is turned on.
pub fn otpauth_uri(secret: &[u8], issuer: &str, account: &str) -> String {
    let mut s = String::from("otpauth://totp/");
    escape(&mut s, issuer);
    s.push(':');
    escape(&mut s, account);
    s.push_str("?secret=");
    let mut b32 = base32(secret);
    s.push_str(&b32);
    crate::wipe_string(&mut b32);
    s.push_str("&issuer=");
    escape(&mut s, issuer);
    s.push_str("&algorithm=SHA1&digits=6&period=30");
    s
}

fn escape(out: &mut String, text: &str) {
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { out.push(b as char) } else {
            out.push('%');
            out.push(b"0123456789ABCDEF"[(b >> 4) as usize] as char);
            out.push(b"0123456789ABCDEF"[(b & 15) as usize] as char);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4226_and_rfc6238_vectors() {
        let key = b"12345678901234567890";
        let hotp_expected = [755224, 287082, 359152, 969429, 338314, 254676, 287922, 162583, 399871, 520489];
        for (i, &e) in hotp_expected.iter().enumerate() { assert_eq!(hotp(key, i as u64), e) }
        // RFC 6238 SHA-1 vectors, last six of the eight digits.
        assert_eq!(code_at(key, 59), 287082);
        assert_eq!(code_at(key, 1111111109), 81804);
        assert_eq!(code_at(key, 1234567890), 5924);
        assert_eq!(code_at(key, 2000000000), 279037);
    }

    #[test]
    fn codes_work_once_and_only_near_now() {
        let key = b"12345678901234567890";
        let step = verify(key, "287082", 59, 0).unwrap();
        assert_eq!(verify(key, "287082", 59, step), None, "replay");
        assert_eq!(verify(key, "081804", 1111111109 + 30, 0), Some(1111111109 / 30), "one step late is fine");
        assert_eq!(verify(key, "081804", 1111111109 + 90, 0), None, "three steps late is not");
        assert_eq!(verify(key, "28708", 59, 0), None);
        assert_eq!(verify(key, "abcdef", 59, 0), None);
    }

    #[test]
    fn base32_round_trip_and_uri() {
        assert_eq!(base32(b"foobar"), "MZXW6YTBOI");
        assert_eq!(unbase32("mzxw 6ytb oi").unwrap(), b"foobar");
        assert_eq!(unbase32("MZXW6YTBOI======").unwrap(), b"foobar");
        let uri = otpauth_uri(b"12345678901234567890", "SexOS", "andreas@x17");
        assert_eq!(uri, "otpauth://totp/SexOS:andreas%40x17?secret=GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=SexOS&algorithm=SHA1&digits=6&period=30");
    }

    #[test]
    fn verify_rejects_empty_secret_and_handles_extreme_timestamps() {
        let key = b"12345678901234567890";
        // Empty secret must never verify even if the computed code matches HMAC-SHA1(b"", step).
        let empty_code = alloc::format!("{:06}", code_at(&[], 59));
        assert_eq!(verify(&[], &empty_code, 59, 0), None);

        // Extreme timestamps do not overflow or panic.
        let max_code = alloc::format!("{:06}", code_at(key, u64::MAX));
        assert_eq!(verify(key, &max_code, u64::MAX, 0), Some(u64::MAX / PERIOD));
        assert_eq!(verify(key, "000000", 0, u64::MAX), None);

        // Replay of an earlier step inside the window is rejected once a later step was accepted.
        let step_now = 1_111_111_109 / PERIOD;
        let prev_code = alloc::format!("{:06}", hotp(key, step_now - 1));
        assert_eq!(verify(key, &prev_code, 1_111_111_109, step_now), None);

        // Malformed base32 strings rejected.
        for bad in ["A", "AB", "====", "MZ=XW", "MZXW6YTBOI=", "MZXW6YTBOI=======", "!!!!"] {
            assert_eq!(unbase32(bad), None, "expected None for {bad:?}");
        }
    }
}
