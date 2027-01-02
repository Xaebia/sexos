// SPDX-License-Identifier: GPL-3.0-only
//! Control frames on ring 0: 32-bit words sent big-endian, then a CRC-32C of
//! those bytes (also big-endian). The frame's type ("PDF") rides in the ring
//! descriptor's SOF and EOF fields, not in the frame.

use crate::regs::FRAME_SIZE;

/// Frame types (protocol defined fields).
pub const PDF_READ: u8 = 1;
pub const PDF_WRITE: u8 = 2;
pub const PDF_ERROR: u8 = 3;
pub const PDF_NOTIFY_ACK: u8 = 4;
pub const PDF_EVENT: u8 = 5;
pub const PDF_XDOMAIN_REQUEST: u8 = 6;
pub const PDF_XDOMAIN_RESPONSE: u8 = 7;
pub const PDF_OVERRIDE: u8 = 8;
pub const PDF_RESET: u8 = 9;
pub const PDF_ICM_EVENT: u8 = 10;
pub const PDF_ICM_COMMAND: u8 = 11;
pub const PDF_ICM_RESPONSE: u8 = 12;

/// Most words a frame holds (256 bytes less the CRC).
pub const MAX_WORDS: usize = (FRAME_SIZE - 4) / 4;

/// Castagnoli reflected polynomial for CRC-32C.
const CRC32C_POLY: u32 = 0x82f6_3b78;

/// Slice-by-8 lookup tables for CRC-32C (8 KiB in `.rodata`, const-generated).
const CRC32C_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ CRC32C_POLY } else { c >> 1 };
            b += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};

/// USB4 / Thunderbolt DROM & Header CRC-8 polynomial (`x^8 + x^2 + x + 1`, MSB-first).
const CRC8_POLY: u8 = 0x07;

/// Slice-by-8 lookup tables for USB4/TB4 CRC-8 (`poly = 0x07`, MSB-first, 2 KiB in `.rodata`).
/// `CRC8_TABLES[k][x]` equals the CRC-8 of `[x, 0, ..., 0]` with `k` trailing zero bytes.
const CRC8_TABLES: [[u8; 256]; 8] = {
    let mut tables = [[0u8; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u8;
        let mut b = 0;
        while b < 8 {
            c = if c & 0x80 != 0 { (c << 1) ^ CRC8_POLY } else { c << 1 };
            b += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            tables[t][i] = tables[0][tables[t - 1][i] as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};

/// Bitmask of PDF values whose frames carry a CRC-32C verified by the receiver.
const CHECKED_PDF_MASK: u16 = (1 << PDF_READ)
    | (1 << PDF_WRITE)
    | (1 << PDF_ERROR)
    | (1 << PDF_NOTIFY_ACK)
    | (1 << PDF_EVENT)
    | (1 << PDF_XDOMAIN_REQUEST)
    | (1 << PDF_XDOMAIN_RESPONSE)
    | (1 << PDF_OVERRIDE)
    | (1 << PDF_RESET);

/// Incremental Slice-by-8 CRC-32C (Castagnoli) starting from an existing CRC value.
#[inline]
pub fn crc32c_update(seed: u32, data: &[u8]) -> u32 {
    let mut c = !seed;
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    let t = &CRC32C_TABLES;
    for chunk in chunks {
        let hi_acc = (t[3][chunk[4] as usize] ^ t[2][chunk[5] as usize])
            ^ (t[1][chunk[6] as usize] ^ t[0][chunk[7] as usize]);
        let lo = c ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let lo_acc = (t[7][(lo & 0xff) as usize] ^ t[6][((lo >> 8) & 0xff) as usize])
            ^ (t[5][((lo >> 16) & 0xff) as usize] ^ t[4][(lo >> 24) as usize]);
        c = lo_acc ^ hi_acc;
    }
    for &b in rem {
        c = t[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// CRC-32C (Castagnoli), as the control channel and USB4 DROM use it.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Incremental Slice-by-8 CRC-8 (`poly = 0x07`, MSB-first), as USB4/TB4 DROM headers use it.
#[inline]
pub fn crc8_update(mut crc: u8, data: &[u8]) -> u8 {
    let t = &CRC8_TABLES;
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let tail = (t[6][chunk[1] as usize] ^ t[5][chunk[2] as usize])
            ^ (t[4][chunk[3] as usize] ^ t[3][chunk[4] as usize])
            ^ (t[2][chunk[5] as usize] ^ t[1][chunk[6] as usize])
            ^ t[0][chunk[7] as usize];
        crc = t[7][(crc ^ chunk[0]) as usize] ^ tail;
    }
    for &b in rem {
        crc = t[0][(crc ^ b) as usize];
    }
    crc
}

/// CRC-8 (`poly = 0x07`, init `0x00`, MSB-first) for USB4/TB4 DROM and control headers.
#[inline]
pub fn crc8(data: &[u8]) -> u8 {
    crc8_update(0, data)
}

/// Writes `words` as a frame into `out`; returns its length with the CRC, or None
/// if empty or if it does not fit.
#[inline]
pub fn encode(words: &[u32], out: &mut [u8]) -> Option<usize> {
    if words.is_empty() || words.len() > MAX_WORDS {
        return None;
    }
    let n = words.len() * 4;
    if out.len() < n + 4 {
        return None;
    }
    for (dst, &w) in out[..n].chunks_exact_mut(4).zip(words.iter()) {
        dst.copy_from_slice(&w.to_be_bytes());
    }
    let crc = crc32c(&out[..n]);
    out[n..n + 4].copy_from_slice(&crc.to_be_bytes());
    Some(n + 4)
}

/// Whether frames of this type carry a CRC the receiver checks (the firmware's
/// own ICM events and responses are not checked).
#[inline(always)]
pub const fn checked(pdf: u8) -> bool {
    pdf < 16 && (CHECKED_PDF_MASK & (1u16 << pdf)) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Size, Crc }

/// A received frame's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words { pub pdf: u8, pub len: usize, pub w: [u32; MAX_WORDS] }
impl Words {
    #[inline]
    pub fn words(&self) -> &[u32] { &self.w[..self.len.min(MAX_WORDS)] }
    #[inline]
    pub fn word(&self, i: usize) -> u32 { if i < self.len.min(MAX_WORDS) { self.w[i] } else { 0 } }
}

/// Zero-allocation decode of a received frame (`bytes` includes its CRC) directly into `out`.
/// Returns the number of decoded 32-bit words.
#[inline]
pub fn decode_into(pdf: u8, bytes: &[u8], out: &mut [u32]) -> Result<usize, Error> {
    if pdf > 0x0f || bytes.len() < 8 || (bytes.len() & 3) != 0 || bytes.len() > FRAME_SIZE {
        return Err(Error::Size);
    }
    let n = bytes.len() - 4;
    let word_count = n >> 2;
    if out.len() < word_count {
        return Err(Error::Size);
    }
    if checked(pdf) && crc32c(&bytes[..n]).to_be_bytes() != bytes[n..] {
        return Err(Error::Crc);
    }
    for (dst, chunk) in out[..word_count].iter_mut().zip(bytes[..n].chunks_exact(4)) {
        *dst = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(word_count)
}

/// Reads a received frame (`bytes` includes its CRC).
#[inline]
pub fn decode(pdf: u8, bytes: &[u8]) -> Result<Words, Error> {
    let mut out = Words { pdf, len: 0, w: [0; MAX_WORDS] };
    out.len = decode_into(pdf, bytes, &mut out.w)?;
    Ok(out)
}

/// Config spaces a control READ/WRITE addresses.
pub const SPACE_HOPS: u8 = 0;
pub const SPACE_PORT: u8 = 1;
pub const SPACE_SWITCH: u8 = 2;
pub const SPACE_COUNTERS: u8 = 3;

/// A config read of `length` dwords at `offset` in a router's `space`: route
/// (two words) then the address word.
#[inline]
pub const fn config_read(route: u64, space: u8, port: u8, offset: u16, length: u8, seq: u8) -> [u32; 3] {
    let address = (offset as u32 & 0x1fff)
        | (length as u32 & 0x3f) << 13
        | (port as u32 & 0x3f) << 19
        | (space as u32 & 3) << 25
        | (seq as u32 & 3) << 27;
    [(route >> 32) as u32 & 0x003f_ffff, route as u32, address]
}

/// The route a control frame names (replies set the top bit of the first word).
#[inline]
pub const fn route_of(w: &Words) -> u64 {
    let w0 = if w.len > 0 && 0 < MAX_WORDS { w.w[0] } else { 0 };
    let w1 = if w.len > 1 && 1 < MAX_WORDS { w.w[1] } else { 0 };
    ((w0 & 0x003f_ffff) as u64) << 32 | w1 as u64
}
