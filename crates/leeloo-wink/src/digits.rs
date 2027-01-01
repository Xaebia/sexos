// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bytes as decimal digits, the way `FIDO:/` QR codes carry CBOR: every 7 bytes (read as a
//! little-endian integer) become 17 digits, and a shorter tail of n bytes becomes
//! `WIDTHS[n]` digits. Digits fit QR numeric mode, which is denser than byte mode.

use alloc::string::String;
use alloc::vec::Vec;

const CHUNK: usize = 7;
const CHUNK_DIGITS: usize = 17;
const WIDTHS: [usize; 8] = [0, 3, 5, 8, 10, 13, 15, 17];

/// Maps remainder digit length `0..=17` to byte count (`0` means invalid tail length).
const TAIL_BYTES: [u8; 18] = [
    0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 4, 0, 0, 5, 0, 6, 0, 7,
];

/// Two-digit ASCII decimal lookup table (`00`..`99`).
const DEC2: &[u8; 200] = b"00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

#[inline]
pub const fn encoded_len(byte_len: usize) -> usize {
    (byte_len / CHUNK) * CHUNK_DIGITS + WIDTHS[byte_len % CHUNK]
}

#[inline(always)]
fn write_dec2(dst: &mut [u8], pos: usize, pair: u32) {
    let idx = (pair as usize) * 2;
    dst[pos] = DEC2[idx];
    dst[pos + 1] = DEC2[idx + 1];
}

#[inline(always)]
fn format_chunk17(mut n: u64, dst: &mut [u8; CHUNK_DIGITS]) {
    // 56-bit max is 72_057_594_037_927_935 -> hi <= 72_057_594 (8 digits), lo < 1e9 (9 digits).
    let mut hi = (n / 1_000_000_000) as u32;
    let mut lo = (n % 1_000_000_000) as u32;
    let _ = &mut n;

    write_dec2(dst, 15, lo % 100); lo /= 100;
    write_dec2(dst, 13, lo % 100); lo /= 100;
    write_dec2(dst, 11, lo % 100); lo /= 100;
    write_dec2(dst, 9, lo % 100);  lo /= 100;
    dst[8] = b'0' + lo as u8;

    write_dec2(dst, 6, hi % 100); hi /= 100;
    write_dec2(dst, 4, hi % 100); hi /= 100;
    write_dec2(dst, 2, hi % 100); hi /= 100;
    write_dec2(dst, 0, hi);
}

#[inline]
fn format_tail(mut n: u64, width: usize, dst: &mut [u8; CHUNK_DIGITS]) {
    let mut i = width;
    while i >= 2 {
        i -= 2;
        write_dec2(dst, i, (n % 100) as u32);
        n /= 100;
    }
    if i == 1 {
        dst[0] = b'0' + n as u8;
    }
}

pub fn encode_into(bytes: &[u8], out: &mut String) {
    out.reserve(encoded_len(bytes.len()));
    // Accumulate ASCII chunks on the stack to validate UTF-8 in bulk (0 unsafe).
    let mut scratch = [0u8; CHUNK_DIGITS * 15]; // 255 bytes
    let mut filled = 0usize;

    let mut chunks = bytes.chunks_exact(CHUNK);
    for chunk in &mut chunks {
        let n = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], 0,
        ]);
        let dst: &mut [u8; CHUNK_DIGITS] =
            (&mut scratch[filled..filled + CHUNK_DIGITS]).try_into().unwrap();
        format_chunk17(n, dst);
        filled += CHUNK_DIGITS;
        if filled == scratch.len() {
            out.push_str(core::str::from_utf8(&scratch).unwrap());
            filled = 0;
        }
    }

    let rem = chunks.remainder();
    if !rem.is_empty() {
        let width = WIDTHS[rem.len()];
        if filled + width > scratch.len() {
            out.push_str(core::str::from_utf8(&scratch[..filled]).unwrap());
            filled = 0;
        }
        let mut v = [0u8; 8];
        v[..rem.len()].copy_from_slice(rem);
        let n = u64::from_le_bytes(v);
        let mut tmp = [0u8; CHUNK_DIGITS];
        format_tail(n, width, &mut tmp);
        scratch[filled..filled + width].copy_from_slice(&tmp[..width]);
        filled += width;
    }

    if filled > 0 {
        out.push_str(core::str::from_utf8(&scratch[..filled]).unwrap());
    }
}

pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(encoded_len(bytes.len()));
    encode_into(bytes, &mut out);
    out
}

#[inline(always)]
fn parse_digits(slice: &[u8]) -> Option<u64> {
    // Callers only pass slices of length <= 17; max 10^17 - 1 fits easily in u64 without overflow.
    let mut v: u64 = 0;
    for &c in slice {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v * 10 + d as u64;
    }
    Some(v)
}

#[inline]
pub(crate) fn decoded_len(digits_len: usize) -> Option<usize> {
    let full = digits_len / CHUNK_DIGITS;
    let rem = digits_len % CHUNK_DIGITS;
    let tail = if rem == 0 {
        0
    } else {
        let n = TAIL_BYTES[rem] as usize;
        if n == 0 {
            return None;
        }
        n
    };
    Some(full * CHUNK + tail)
}

#[cfg(feature = "crypto")]
pub(crate) fn decode_into_slice(digits: &str, dst: &mut [u8]) -> Option<usize> {
    let d = digits.as_bytes();
    let total = decoded_len(d.len())?;
    if total > dst.len() {
        return None;
    }
    let mut pos = 0usize;
    let mut chunks = d.chunks_exact(CHUNK_DIGITS);
    for chunk in &mut chunks {
        let v = parse_digits(chunk)?;
        if v >> 56 != 0 {
            return None;
        }
        dst[pos..pos + CHUNK].copy_from_slice(&v.to_le_bytes()[..CHUNK]);
        pos += CHUNK;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let n_bytes = TAIL_BYTES[rem.len()] as usize;
        let v = parse_digits(rem)?;
        if v >> (n_bytes * 8) != 0 {
            return None;
        }
        dst[pos..pos + n_bytes].copy_from_slice(&v.to_le_bytes()[..n_bytes]);
        pos += n_bytes;
    }
    Some(pos)
}

pub fn decode(digits: &str) -> Option<Vec<u8>> {
    let d = digits.as_bytes();
    let total = decoded_len(d.len())?;
    let mut out = Vec::with_capacity(total);
    let mut chunks = d.chunks_exact(CHUNK_DIGITS);
    for chunk in &mut chunks {
        let v = parse_digits(chunk)?;
        if v >> 56 != 0 {
            return None;
        }
        out.extend_from_slice(&v.to_le_bytes()[..CHUNK]);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let n_bytes = TAIL_BYTES[rem.len()] as usize;
        let v = parse_digits(rem)?;
        if v >> (n_bytes * 8) != 0 {
            return None;
        }
        out.extend_from_slice(&v.to_le_bytes()[..n_bytes]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chromium_golden() {
        // Chromium v2_handshake_unittest.cc: "The encoding ... should not change."
        assert_eq!(encode(&[b'a', b'b', 255]), "16736865");
    }

    #[test]
    fn round_trips_every_length() {
        let data: Vec<u8> = (0..40u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
        for n in 0..data.len() {
            assert_eq!(decode(&encode(&data[..n])).unwrap(), &data[..n]);
        }
        assert_eq!(decode(&encode(&[0xFF; 7])).unwrap(), [0xFF; 7]);
    }

    #[test]
    fn refuses_bad_digits() {
        assert!(decode("a").is_none());
        assert!(decode("abc").is_none());
        assert!(decode("999").is_none()); // 999 > 0xFF
        assert!(decode("0000").is_none()); // no tail is 4 digits long
    }
}
