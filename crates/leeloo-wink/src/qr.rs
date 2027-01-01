// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! QR Code Model 2 encoder (ISO/IEC 18004): numeric, alphanumeric and byte segments,
//! versions 1 to 40, all four error-correction levels, automatic mask choice.
//!
//! The lock screen uses it for the `FIDO:/` sign-in code ([`fido_code`]); any other part of
//! the system can use [`QrCode::encode_text`] (Wi-Fi sharing, pairing...).

use alloc::vec;
use alloc::vec::Vec;

use crate::{Error, Result};

/// How much of the code can be damaged (or covered by a logo) and still read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ecc {
    /// About 7 %.
    Low,
    /// About 15 %.
    Medium,
    /// About 25 %.
    Quartile,
    /// About 30 %: enough for a small logo in the middle.
    High,
}

impl Ecc {
    fn idx(self) -> usize { self as usize }
    fn format_bits(self) -> u32 {
        match self { Ecc::Low => 1, Ecc::Medium => 0, Ecc::Quartile => 3, Ecc::High => 2 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode { Numeric, Alphanumeric, Byte }

impl Mode {
    fn indicator(self) -> u32 { match self { Mode::Numeric => 1, Mode::Alphanumeric => 2, Mode::Byte => 4 } }
    fn count_bits(self, ver: usize) -> usize {
        let i = if ver <= 9 { 0 } else if ver <= 26 { 1 } else { 2 };
        match self { Mode::Numeric => [10, 12, 14][i], Mode::Alphanumeric => [9, 11, 13][i], Mode::Byte => [8, 16, 16][i] }
    }
}

const ALNUM: &[u8; 45] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

/// 256-entry O(1) alphanumeric lookup table (`0xFF` = invalid; safe for all bytes including >= 0x7F).
const ALNUM_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = 0;
    while i < ALNUM.len() {
        lut[ALNUM[i] as usize] = i as u8;
        i += 1;
    }
    lut
};

/// MSB-first packed bit buffer (8x smaller than `Vec<bool>` and zero bool-to-byte repack).
#[derive(Debug, Clone)]
struct BitBuf {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitBuf {
    #[inline]
    fn with_bit_capacity(bit_cap: usize) -> Self {
        Self { bytes: Vec::with_capacity(bit_cap.div_ceil(8)), bits: 0 }
    }

    #[inline]
    fn push_bits(&mut self, val: u32, mut n: usize) {
        while n > 0 {
            let rem = self.bits & 7;
            if rem == 0 {
                self.bytes.push(0);
            }
            let space = 8 - rem;
            let take = n.min(space);
            let chunk = ((val >> (n - take)) & ((1u32 << take) - 1)) as u8;
            *self.bytes.last_mut().unwrap() |= chunk << (space - take);
            self.bits += take;
            n -= take;
        }
    }

    #[inline]
    fn extend_from(&mut self, src: &BitBuf) {
        if src.bits == 0 {
            return;
        }
        let shift = self.bits & 7;
        if shift == 0 {
            self.bytes.extend_from_slice(&src.bytes);
            self.bits += src.bits;
            return;
        }
        let rshift = 8 - shift;
        let new_bits = self.bits + src.bits;
        let needed_bytes = new_bits.div_ceil(8);
        self.bytes.reserve(needed_bytes.saturating_sub(self.bytes.len()) + 1);
        for &b in &src.bytes {
            *self.bytes.last_mut().unwrap() |= b >> shift;
            self.bytes.push(b << rshift);
        }
        self.bytes.truncate(needed_bytes);
        self.bits = new_bits;
    }
}

/// A run of data in one mode.
#[derive(Debug, Clone)]
pub struct Segment { mode: Mode, chars: usize, bits: BitBuf }

impl Segment {
    /// Decimal digits only.
    pub fn numeric(digits: &str) -> Result<Segment> {
        let d = digits.as_bytes();
        let mut bits = BitBuf::with_bit_capacity(d.len() * 10 / 3 + 4);
        let mut chunks = d.chunks_exact(3);
        for group in &mut chunks {
            let a = group[0].wrapping_sub(b'0');
            let b = group[1].wrapping_sub(b'0');
            let c = group[2].wrapping_sub(b'0');
            if a > 9 || b > 9 || c > 9 {
                return Err(Error::Malformed);
            }
            bits.push_bits((a as u32) * 100 + (b as u32) * 10 + (c as u32), 10);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut v = 0u32;
            for &ch in rem {
                let digit = ch.wrapping_sub(b'0');
                if digit > 9 {
                    return Err(Error::Malformed);
                }
                v = v * 10 + digit as u32;
            }
            bits.push_bits(v, rem.len() * 3 + 1);
        }
        Ok(Segment { mode: Mode::Numeric, chars: d.len(), bits })
    }

    /// Digits, capital letters, space and `$%*+-./:`.
    pub fn alphanumeric(text: &str) -> Result<Segment> {
        let t = text.as_bytes();
        let mut bits = BitBuf::with_bit_capacity(t.len() * 11 / 2 + 6);
        let mut pairs = t.chunks_exact(2);
        for pair in &mut pairs {
            let a = ALNUM_LUT[pair[0] as usize];
            let b = ALNUM_LUT[pair[1] as usize];
            if a == 0xFF || b == 0xFF {
                return Err(Error::Malformed);
            }
            bits.push_bits((a as u32) * 45 + (b as u32), 11);
        }
        if let Some(&last) = pairs.remainder().first() {
            let a = ALNUM_LUT[last as usize];
            if a == 0xFF {
                return Err(Error::Malformed);
            }
            bits.push_bits(a as u32, 6);
        }
        Ok(Segment { mode: Mode::Alphanumeric, chars: t.len(), bits })
    }

    pub fn bytes(data: &[u8]) -> Segment {
        Segment {
            mode: Mode::Byte,
            chars: data.len(),
            bits: BitBuf { bytes: data.to_vec(), bits: data.len() * 8 },
        }
    }

    fn total_bits(segs: &[Segment], ver: usize) -> Option<usize> {
        let mut n = 0usize;
        for s in segs {
            let cb = s.mode.count_bits(ver);
            if s.chars >= 1 << cb { return None }
            n += 4 + cb + s.bits.bits;
        }
        Some(n)
    }
}

/// A finished symbol: `size` × `size` modules, dark = true.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrCode {
    pub version: usize,
    pub size: usize,
    pub ecc: Ecc,
    pub mask: u8,
    /// 0 = light, 1 = dark.
    modules: Vec<u8>,
}

/// The sign-in code for a `FIDO:/` string: the prefix in alphanumeric mode and the digits in
/// numeric mode, at least `Quartile` so a logo can sit in the middle.
pub fn fido_code(fido_url: &str) -> Result<QrCode> {
    let digits = fido_url.strip_prefix("FIDO:/").ok_or(Error::Malformed)?;
    QrCode::encode_segments(&[Segment::alphanumeric("FIDO:/")?, Segment::numeric(digits)?], Ecc::Quartile)
}

impl QrCode {
    /// Picks the densest mode the whole text allows.
    pub fn encode_text(text: &str, ecc: Ecc) -> Result<QrCode> {
        let seg = Segment::numeric(text).or_else(|_| Segment::alphanumeric(text)).unwrap_or_else(|_| Segment::bytes(text.as_bytes()));
        QrCode::encode_segments(&[seg], ecc)
    }

    /// The smallest version that holds `segs` at `ecc` (raised to a stronger level when it
    /// still fits that version).
    pub fn encode_segments(segs: &[Segment], ecc: Ecc) -> Result<QrCode> {
        let (ver, used) = (1..=40)
            .find_map(|v| Segment::total_bits(segs, v).filter(|&n| n <= data_codewords(v, ecc) * 8).map(|n| (v, n)))
            .ok_or(Error::TooLarge)?;
        let mut ecc = ecc;
        for better in [Ecc::Medium, Ecc::Quartile, Ecc::High] {
            if better > ecc && used <= data_codewords(ver, better) * 8 { ecc = better }
        }

        let data_cw = data_codewords(ver, ecc);
        let capacity = data_cw * 8;
        let mut bits = BitBuf::with_bit_capacity(capacity);
        for s in segs {
            bits.push_bits(s.mode.indicator(), 4);
            bits.push_bits(s.chars as u32, s.mode.count_bits(ver));
            bits.extend_from(&s.bits);
        }
        let term = (capacity - bits.bits).min(4);
        bits.bits += term;
        // Align to next byte boundary (trailing bits are already 0).
        bits.bits = (bits.bits + 7) & !7;
        bits.bytes.resize(bits.bits >> 3, 0);
        let mut pad_idx = 0usize;
        const PAD: [u8; 2] = [0xEC, 0x11];
        while bits.bytes.len() < data_cw {
            bits.bytes.push(PAD[pad_idx]);
            pad_idx ^= 1;
        }

        Ok(QrCode::from_codewords(ver, ecc, &bits.bytes))
    }

    fn from_codewords(ver: usize, ecc: Ecc, data: &[u8]) -> QrCode {
        let size = ver * 4 + 17;
        let mut q = QrCode { version: ver, size, ecc, mask: 0, modules: vec![0u8; size * size] };
        let mut function = vec![0u8; size * size];
        q.draw_function_patterns(&mut function);
        let all = add_ecc_and_interleave(data, ver, ecc);
        q.draw_codewords(&all, &function);

        let mut best = (u32::MAX, 0u8);
        for m in 0..8u8 {
            q.apply_mask(m, &function);
            q.write_format_modules(m);
            let p = q.penalty();
            if p < best.0 { best = (p, m) }
            q.apply_mask(m, &function); // XOR again undoes it
        }
        q.mask = best.1;
        q.apply_mask(best.1, &function);
        q.write_format_modules(best.1);
        q
    }

    /// Whether the module at column `x`, row `y` is dark. Outside the symbol is light.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        x < self.size && y < self.size && self.modules[y * self.size + x] != 0
    }

    #[inline(always)]
    fn set(&mut self, x: usize, y: usize, dark: bool, function: &mut [u8]) {
        let idx = y * self.size + x;
        self.modules[idx] = dark as u8;
        function[idx] = 1;
    }

    fn draw_function_patterns(&mut self, f: &mut [u8]) {
        let size = self.size;
        for i in 0..size {
            self.set(6, i, i % 2 == 0, f);
            self.set(i, 6, i % 2 == 0, f);
        }
        self.draw_finder(3, 3, f);
        self.draw_finder(size as i32 - 4, 3, f);
        self.draw_finder(3, size as i32 - 4, f);

        let (pos, n) = alignment_positions(self.version);
        for i in 0..n {
            for j in 0..n {
                if (i == 0 && j == 0) || (i == 0 && j == n - 1) || (i == n - 1 && j == 0) { continue }
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let dark = dx.abs().max(dy.abs()) != 1;
                        self.set((pos[i] as i32 + dx) as usize, (pos[j] as i32 + dy) as usize, dark, f);
                    }
                }
            }
        }
        self.draw_format(0, f); // reserves the format area; real bits come with the mask
        if self.version >= 7 {
            let mut rem = self.version as u32;
            for _ in 0..12 { rem = (rem << 1) ^ ((rem >> 11) * 0x1F25) }
            let bits = (self.version as u32) << 12 | rem;
            for i in 0..18 {
                let dark = bits >> i & 1 != 0;
                let a = size - 11 + i % 3;
                let b = i / 3;
                self.set(a, b, dark, f);
                self.set(b, a, dark, f);
            }
        }
    }

    fn draw_finder(&mut self, cx: i32, cy: i32, f: &mut [u8]) {
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let (x, y) = (cx + dx, cy + dy);
                if x < 0 || y < 0 || x >= self.size as i32 || y >= self.size as i32 { continue }
                let d = dx.abs().max(dy.abs());
                self.set(x as usize, y as usize, d != 2 && d != 4, f);
            }
        }
    }

    #[inline]
    fn format_word(&self, mask: u8) -> u32 {
        let data = self.ecc.format_bits() << 3 | mask as u32;
        let mut rem = data;
        for _ in 0..10 { rem = (rem << 1) ^ ((rem >> 9) * 0x537) }
        (data << 10 | rem) ^ 0x5412
    }

    fn draw_format(&mut self, mask: u8, f: &mut [u8]) {
        let bits = self.format_word(mask);
        let bit = |i: usize| bits >> i & 1 != 0;
        let size = self.size;
        for i in 0..=5 { self.set(8, i, bit(i), f) }
        self.set(8, 7, bit(6), f);
        self.set(8, 8, bit(7), f);
        self.set(7, 8, bit(8), f);
        for i in 9..15 { self.set(14 - i, 8, bit(i), f) }
        for i in 0..8 { self.set(size - 1 - i, 8, bit(i), f) }
        for i in 8..15 { self.set(8, size - 15 + i, bit(i), f) }
        self.set(8, size - 8, true, f);
    }

    fn write_format_modules(&mut self, mask: u8) {
        let bits = self.format_word(mask);
        let bit = |i: usize| ((bits >> i) & 1) as u8;
        let size = self.size;
        for i in 0..=5 { self.modules[i * size + 8] = bit(i) }
        self.modules[7 * size + 8] = bit(6);
        self.modules[8 * size + 8] = bit(7);
        self.modules[8 * size + 7] = bit(8);
        for i in 9..15 { self.modules[8 * size + (14 - i)] = bit(i) }
        for i in 0..8 { self.modules[8 * size + (size - 1 - i)] = bit(i) }
        for i in 8..15 { self.modules[(size - 15 + i) * size + 8] = bit(i) }
        self.modules[(size - 8) * size + 8] = 1;
    }

    fn draw_codewords(&mut self, data: &[u8], f: &[u8]) {
        let size = self.size;
        let total = data.len() * 8;
        let mut i = 0;
        let mut right = size as i32 - 1;
        while right >= 1 {
            if right == 6 { right = 5 }
            let upward = (right + 1) & 2 == 0;
            for vert in 0..size {
                let y = if upward { size - 1 - vert } else { vert };
                let row_off = y * size;
                for j in 0..2 {
                    let x = (right - j) as usize;
                    let idx = row_off + x;
                    if f[idx] == 0 && i < total {
                        self.modules[idx] = (data[i >> 3] >> (7 - (i & 7))) & 1;
                        i += 1;
                    }
                }
            }
            right -= 2;
        }
    }

    fn apply_mask(&mut self, mask: u8, f: &[u8]) {
        const MASK6: [[u8; 6]; 6] = {
            let mut t = [[0u8; 6]; 6];
            let mut y = 0;
            while y < 6 {
                let mut x = 0;
                while x < 6 {
                    t[y][x] = (((x * y) % 2 + (x * y) % 3) % 2 == 0) as u8;
                    x += 1;
                }
                y += 1;
            }
            t
        };
        const MASK7: [[u8; 6]; 6] = {
            let mut t = [[0u8; 6]; 6];
            let mut y = 0;
            while y < 6 {
                let mut x = 0;
                while x < 6 {
                    t[y][x] = (((x + y) % 2 + (x * y) % 3) % 2 == 0) as u8;
                    x += 1;
                }
                y += 1;
            }
            t
        };
        let size = self.size;
        let modules = &mut self.modules;
        match mask {
            0 => {
                for y in 0..size {
                    let off = y * size;
                    let mut x = y & 1;
                    while x < size {
                        modules[off + x] ^= 1 ^ f[off + x];
                        x += 2;
                    }
                }
            }
            1 => {
                let mut y = 0;
                while y < size {
                    let off = y * size;
                    for (m, &fu) in modules[off..off + size].iter_mut().zip(&f[off..off + size]) {
                        *m ^= 1 ^ fu;
                    }
                    y += 2;
                }
            }
            2 => {
                for y in 0..size {
                    let off = y * size;
                    let mut x = 0;
                    while x < size {
                        modules[off + x] ^= 1 ^ f[off + x];
                        x += 3;
                    }
                }
            }
            3 => {
                let mut ym3 = 0usize;
                for y in 0..size {
                    let off = y * size;
                    let mut x = if ym3 == 0 { 0 } else { 3 - ym3 };
                    while x < size {
                        modules[off + x] ^= 1 ^ f[off + x];
                        x += 3;
                    }
                    ym3 += 1;
                    if ym3 == 3 { ym3 = 0; }
                }
            }
            4 => {
                for y in 0..size {
                    let off = y * size;
                    let mut x = ((y >> 1) & 1) * 3;
                    while x < size {
                        let end = (x + 3).min(size);
                        for k in x..end {
                            modules[off + k] ^= 1 ^ f[off + k];
                        }
                        x += 6;
                    }
                }
            }
            5 => {
                const STEP: [usize; 6] = [1, 6, 3, 2, 3, 6];
                let mut ym6 = 0usize;
                for y in 0..size {
                    let off = y * size;
                    let step = STEP[ym6];
                    let mut x = 0;
                    while x < size {
                        modules[off + x] ^= 1 ^ f[off + x];
                        x += step;
                    }
                    ym6 += 1;
                    if ym6 == 6 { ym6 = 0; }
                }
            }
            6 | 7 => {
                let tbl = if mask == 6 { &MASK6 } else { &MASK7 };
                let mut ym6 = 0usize;
                for y in 0..size {
                    let off = y * size;
                    let pat = &tbl[ym6];
                    let m_row = &mut modules[off..off + size];
                    let f_row = &f[off..off + size];
                    let mut x = 0;
                    while x + 6 <= size {
                        for k in 0..6 {
                            m_row[x + k] ^= pat[k] & (1 ^ f_row[x + k]);
                        }
                        x += 6;
                    }
                    for k in 0..(size - x) {
                        m_row[x + k] ^= pat[k] & (1 ^ f_row[x + k]);
                    }
                    ym6 += 1;
                    if ym6 == 6 { ym6 = 0; }
                }
            }
            _ => unreachable!(),
        }
    }

    /// The standard's penalty score (lower reads better), fused into one row-major pass.
    fn penalty(&self) -> u32 {
        let n = self.size;
        let modules = &self.modules;
        let mut score = 0u32;
        let mut dark = 0i64;
        // Max QR Version 40 size is 177.
        let mut col_run = [0u8; 177];
        let mut col_win = [0u16; 177];

        for y in 0..n {
            let row = &modules[y * n..(y + 1) * n];
            let first = row[0];
            let mut h_run = 1u32;
            let mut h_prev = first;
            let mut h_win = first as u16;
            dark += first as i64;

            if y == 0 {
                col_run[0] = 1;
                col_win[0] = first as u16;
                for x in 1..n {
                    let c = row[x];
                    dark += c as i64;
                    if c == h_prev {
                        h_run += 1;
                    } else {
                        if h_run >= 5 { score += 3 + h_run - 5; }
                        h_run = 1;
                        h_prev = c;
                    }
                    h_win = ((h_win << 1) | c as u16) & 0x7FF;
                    if h_win == 0x05D || h_win == 0x5D0 { score += 40; }
                    col_run[x] = 1;
                    col_win[x] = c as u16;
                }
            } else {
                let prev_row = &modules[(y - 1) * n..y * n];
                let mut prev_ul = prev_row[0];
                if first == prev_ul {
                    col_run[0] += 1;
                } else {
                    if col_run[0] >= 5 { score += 3 + (col_run[0] as u32) - 5; }
                    col_run[0] = 1;
                }
                let cw0 = ((col_win[0] << 1) | first as u16) & 0x7FF;
                col_win[0] = cw0;
                if cw0 == 0x05D || cw0 == 0x5D0 { score += 40; }

                for x in 1..n {
                    let c = row[x];
                    let u = prev_row[x];
                    dark += c as i64;
                    if c == h_prev {
                        h_run += 1;
                    } else {
                        if h_run >= 5 { score += 3 + h_run - 5; }
                        h_run = 1;
                    }
                    if c == h_prev && c == u && c == prev_ul {
                        score += 3;
                    }
                    h_prev = c;
                    prev_ul = u;

                    h_win = ((h_win << 1) | c as u16) & 0x7FF;
                    if h_win == 0x05D || h_win == 0x5D0 { score += 40; }

                    if c == u {
                        col_run[x] += 1;
                    } else {
                        if col_run[x] >= 5 { score += 3 + (col_run[x] as u32) - 5; }
                        col_run[x] = 1;
                    }
                    let cw = ((col_win[x] << 1) | c as u16) & 0x7FF;
                    col_win[x] = cw;
                    if cw == 0x05D || cw == 0x5D0 { score += 40; }
                }
            }

            if h_run >= 5 { score += 3 + h_run - 5; }
            for _ in 0..4 {
                h_win = (h_win << 1) & 0x7FF;
                if h_win == 0x5D0 { score += 40; }
            }
        }

        for x in 0..n {
            if col_run[x] >= 5 {
                score += 3 + (col_run[x] as u32) - 5;
            }
            let mut cw = col_win[x];
            for _ in 0..4 {
                cw = (cw << 1) & 0x7FF;
                if cw == 0x5D0 { score += 40; }
            }
        }

        let total = (n * n) as i64;
        let k = ((dark * 20 - total * 10).abs() + total - 1) / total - 1;
        score + 10 * k as u32
    }
}

fn alignment_positions(ver: usize) -> ([usize; 7], usize) {
    let mut p = [0usize; 7];
    if ver == 1 { return (p, 0) }
    let n = ver / 7 + 2;
    let step = (ver * 8 + n * 3 + 5) / (n * 4 - 4) * 2;
    let size = ver * 4 + 17;
    p[0] = 6;
    for i in 0..n - 1 {
        p[n - 1 - i] = size - 7 - i * step;
    }
    (p, n)
}

fn raw_data_modules(ver: usize) -> usize {
    let mut r = (16 * ver + 128) * ver + 64;
    if ver >= 2 {
        let n = ver / 7 + 2;
        r -= (25 * n - 10) * n - 55;
        if ver >= 7 { r -= 36 }
    }
    r
}

fn data_codewords(ver: usize, ecc: Ecc) -> usize {
    raw_data_modules(ver) / 8 - ECC_PER_BLOCK[ecc.idx()][ver] as usize * BLOCKS[ecc.idx()][ver] as usize
}

fn add_ecc_and_interleave(data: &[u8], ver: usize, ecc: Ecc) -> Vec<u8> {
    let blocks = BLOCKS[ecc.idx()][ver] as usize;
    let ecc_len = ECC_PER_BLOCK[ecc.idx()][ver] as usize;
    let raw = raw_data_modules(ver) / 8;
    let short_blocks = blocks - raw % blocks;
    let short_len = raw / blocks;
    let data_col = short_len - ecc_len;
    let (div_buf, div_len) = rs_divisor(ecc_len);
    let divisor = &div_buf[..div_len];

    // Store only ECC remainders (data is interleaved directly from `data` without copying).
    let mut ecc_buf = vec![0u8; blocks * ecc_len];
    let mut k = 0;
    for i in 0..blocks {
        let len = data_col + usize::from(i >= short_blocks);
        rs_remainder_into(&data[k..k + len], divisor, &mut ecc_buf[i * ecc_len..(i + 1) * ecc_len]);
        k += len;
    }

    let mut out = Vec::with_capacity(raw);
    let long_start = short_blocks * data_col;
    let long_len = data_col + 1;
    // Interleave data codewords across short and long blocks.
    for col in 0..data_col {
        for i in 0..short_blocks {
            out.push(data[i * data_col + col]);
        }
        for j in 0..(blocks - short_blocks) {
            out.push(data[long_start + j * long_len + col]);
        }
    }
    // Extra trailing data byte for long blocks.
    for j in 0..(blocks - short_blocks) {
        out.push(data[long_start + j * long_len + data_col]);
    }
    // Interleave ECC codewords.
    for col in 0..ecc_len {
        for i in 0..blocks {
            out.push(ecc_buf[i * ecc_len + col]);
        }
    }
    out
}

/// GF(256) anti-log (doubled to 512 bytes to avoid modulo on sum of logs) and log tables
/// for QR Code's irreducible polynomial x^8 + x^4 + x^3 + x^2 + 1 (`0x11D`).
const GF_TABLES: ([u8; 512], [u8; 256]) = {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x: u16 = 1;
    let mut i = 0;
    while i < 255 {
        exp[i] = x as u8;
        exp[i + 255] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if x & 0x100 != 0 {
            x ^= 0x11D;
        }
        i += 1;
    }
    exp[510] = exp[0];
    exp[511] = exp[1];
    (exp, log)
};

const GF_EXP: &[u8; 512] = &GF_TABLES.0;
const GF_LOG: &[u8; 256] = &GF_TABLES.1;

#[inline(always)]
const fn gf_mul(x: u8, y: u8) -> u8 {
    let nz = ((x != 0) & (y != 0)) as u8;
    nz.wrapping_neg() & GF_EXP[GF_LOG[x as usize] as usize + GF_LOG[y as usize] as usize]
}

fn rs_divisor(degree: usize) -> ([u8; 30], usize) {
    debug_assert!(degree > 0 && degree <= 30);
    let mut r = [0u8; 30];
    r[degree - 1] = 1;
    let mut root = 1u8;
    for _ in 0..degree {
        for j in 0..degree {
            r[j] = gf_mul(r[j], root);
            if j + 1 < degree { r[j] ^= r[j + 1] }
        }
        root = gf_mul(root, 0x02);
    }
    (r, degree)
}

#[inline(always)]
fn xor_gf_scaled(dst: &mut [u8], coeffs: &[u8], log_f: usize) {
    for (slot, &y) in dst.iter_mut().zip(coeffs) {
        let nz = ((y != 0) as u8).wrapping_neg();
        *slot ^= nz & GF_EXP[GF_LOG[y as usize] as usize + log_f];
    }
}

fn rs_remainder_into(data: &[u8], divisor: &[u8], r: &mut [u8]) {
    let deg = divisor.len();
    debug_assert_eq!(r.len(), deg);
    r.fill(0);
    if deg == 0 {
        return;
    }
    let mut head = 0usize;
    for &b in data {
        let factor = b ^ r[head];
        r[head] = 0;
        head += 1;
        if head == deg {
            head = 0;
        }
        if factor != 0 {
            let log_f = GF_LOG[factor as usize] as usize;
            let split = deg - head;
            xor_gf_scaled(&mut r[head..], &divisor[..split], log_f);
            xor_gf_scaled(&mut r[..head], &divisor[split..], log_f);
        }
    }
    r.rotate_left(head);
}

#[cfg(test)]
fn rs_remainder(data: &[u8], divisor: &[u8]) -> Vec<u8> {
    let mut r = vec![0u8; divisor.len()];
    rs_remainder_into(data, divisor, &mut r);
    r
}

const ECC_PER_BLOCK: [[i8; 41]; 4] = [
    [-1, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [-1, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28],
    [-1, 13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [-1, 17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
];

const BLOCKS: [[i8; 41]; 4] = [
    [-1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    [-1, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    [-1, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    [-1, 1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacities_match_the_standard() {
        // Data codewords from ISO/IEC 18004 Table 7.
        assert_eq!(data_codewords(1, Ecc::Low), 19);
        assert_eq!(data_codewords(1, Ecc::High), 9);
        assert_eq!(data_codewords(7, Ecc::Medium), 124);
        assert_eq!(data_codewords(10, Ecc::Quartile), 154);
        assert_eq!(data_codewords(40, Ecc::Low), 2956);
        assert_eq!(data_codewords(40, Ecc::High), 1276);
        let (p32, n32) = alignment_positions(32);
        assert_eq!(&p32[..n32], [6, 34, 60, 86, 112, 138]);
        let (p7, n7) = alignment_positions(7);
        assert_eq!(&p7[..n7], [6, 22, 38]);
    }

    #[test]
    fn hello_world_version_1() {
        // The well-known "HELLO WORLD" at level Q: 11 chars alphanumeric, version 1.
        let q = QrCode::encode_segments(&[Segment::alphanumeric("HELLO WORLD").unwrap()], Ecc::Quartile).unwrap();
        assert_eq!((q.version, q.size), (1, 21));
        // Its data + ECC codewords as published in the Thonky tutorial.
        let data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236];
        assert_eq!(add_ecc_and_interleave(&data, 1, Ecc::Quartile)[13..], [168, 72, 22, 82, 217, 54, 156, 0, 46, 15, 180, 122, 16]);
    }

    #[test]
    fn rejects_what_a_mode_cannot_hold() {
        assert!(Segment::numeric("12a").is_err());
        assert!(Segment::alphanumeric("lower").is_err());
        assert!(QrCode::encode_text(&"9".repeat(8000), Ecc::Low).is_err());
    }

    fn gf_mul_bitwise(x: u8, y: u8) -> u8 {
        let mut z: u32 = 0;
        for i in (0..8).rev() {
            z = (z << 1) ^ ((z >> 7) * 0x11D);
            z ^= ((y as u32 >> i) & 1) * x as u32;
        }
        z as u8
    }

    #[test]
    fn gf_lut_exact_parity_across_all_256x256_pairs() {
        for x in 0..=255u8 {
            for y in 0..=255u8 {
                assert_eq!(gf_mul(x, y), gf_mul_bitwise(x, y), "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn rs_remainder_matches_naive_across_degrees_and_lengths() {
        fn rs_remainder_ref(data: &[u8], divisor: &[u8]) -> Vec<u8> {
            let mut r = vec![0u8; divisor.len()];
            for &b in data {
                let factor = b ^ r.remove(0);
                r.push(0);
                for (x, &y) in r.iter_mut().zip(divisor) {
                    *x ^= gf_mul_bitwise(y, factor);
                }
            }
            r
        }

        for degree in [1, 2, 7, 10, 15, 18, 22, 26, 28, 30] {
            let (div_buf, div_len) = rs_divisor(degree);
            let divisor = &div_buf[..div_len];
            for len in [0, 1, 7, 31, 122] {
                let data: Vec<u8> = (0..len).map(|i| (i * 73 + degree * 19 + 5) as u8).collect();
                assert_eq!(rs_remainder(&data, divisor), rs_remainder_ref(&data, divisor), "deg={degree} len={len}");
            }
        }
    }

    #[test]
    fn add_ecc_and_interleave_matches_reference_all_versions() {
        fn ref_ecc(data: &[u8], ver: usize, ecc: Ecc) -> Vec<u8> {
            let blocks = BLOCKS[ecc.idx()][ver] as usize;
            let ecc_len = ECC_PER_BLOCK[ecc.idx()][ver] as usize;
            let raw = raw_data_modules(ver) / 8;
            let short_blocks = blocks - raw % blocks;
            let short_len = raw / blocks;
            let mut divisor = vec![0u8; ecc_len];
            divisor[ecc_len - 1] = 1;
            let mut root = 1u8;
            for _ in 0..ecc_len {
                for j in 0..ecc_len {
                    divisor[j] = gf_mul_bitwise(divisor[j], root);
                    if j + 1 < ecc_len { divisor[j] ^= divisor[j + 1] }
                }
                root = gf_mul_bitwise(root, 0x02);
            }
            let mut all: Vec<Vec<u8>> = Vec::with_capacity(blocks);
            let mut k = 0;
            for i in 0..blocks {
                let len = short_len - ecc_len + usize::from(i >= short_blocks);
                let mut block = data[k..k + len].to_vec();
                k += len;
                let mut rem = vec![0u8; ecc_len];
                for &b in &block {
                    let factor = b ^ rem.remove(0);
                    rem.push(0);
                    for (x, &y) in rem.iter_mut().zip(&divisor) { *x ^= gf_mul_bitwise(y, factor) }
                }
                if i < short_blocks { block.push(0) }
                block.extend_from_slice(&rem);
                all.push(block);
            }
            let mut out = Vec::with_capacity(raw);
            for i in 0..all[0].len() {
                for (j, b) in all.iter().enumerate() {
                    if i != short_len - ecc_len || j >= short_blocks { out.push(b[i]) }
                }
            }
            out
        }

        for ver in 1..=40 {
            for ecc in [Ecc::Low, Ecc::Medium, Ecc::Quartile, Ecc::High] {
                let n = data_codewords(ver, ecc);
                let data: Vec<u8> = (0..n).map(|i| ((i * 131 + ver * 17 + ecc.idx()) & 0xFF) as u8).collect();
                assert_eq!(add_ecc_and_interleave(&data, ver, ecc), ref_ecc(&data, ver, ecc), "ver={ver} ecc={ecc:?}");
            }
        }
    }

    #[test]
    fn fast_mask_and_fused_penalty_match_naive_across_all_8_masks() {
        fn ref_apply_mask(modules: &mut [u8], size: usize, mask: u8, f: &[u8]) {
            for y in 0..size {
                for x in 0..size {
                    let flip = match mask {
                        0 => (x + y) % 2 == 0,
                        1 => y % 2 == 0,
                        2 => x % 3 == 0,
                        3 => (x + y) % 3 == 0,
                        4 => (x / 3 + y / 2) % 2 == 0,
                        5 => x * y % 2 + x * y % 3 == 0,
                        6 => (x * y % 2 + x * y % 3) % 2 == 0,
                        _ => ((x + y) % 2 + x * y % 3) % 2 == 0,
                    };
                    if flip && f[y * size + x] == 0 {
                        modules[y * size + x] ^= 1;
                    }
                }
            }
        }

        fn ref_penalty(q: &QrCode) -> u32 {
            let n = q.size;
            let mut score = 0u32;
            for horizontal in [true, false] {
                for a in 0..n {
                    let at = |b: usize| if horizontal { q.get(b, a) } else { q.get(a, b) };
                    let mut run = 1u32;
                    for b in 1..n {
                        if at(b) == at(b - 1) { run += 1 } else { if run >= 5 { score += 3 + run - 5 } run = 1 }
                    }
                    if run >= 5 { score += 3 + run - 5 }
                    const PAT: [bool; 7] = [true, false, true, true, true, false, true];
                    for b in 0..n.saturating_sub(6) {
                        if (0..7).all(|k| at(b + k) == PAT[k]) {
                            let light = |from: isize| (from..from + 4).all(|k| k < 0 || k as usize >= n || !at(k as usize));
                            if light(b as isize - 4) { score += 40 }
                            if light(b as isize + 7) { score += 40 }
                        }
                    }
                }
            }
            for y in 0..n - 1 {
                for x in 0..n - 1 {
                    let c = q.get(x, y);
                    if c == q.get(x + 1, y) && c == q.get(x, y + 1) && c == q.get(x + 1, y + 1) { score += 3 }
                }
            }
            let dark = q.modules.iter().filter(|&&d| d != 0).count() as i64;
            let total = (n * n) as i64;
            let k = ((dark * 20 - total * 10).abs() + total - 1) / total - 1;
            score + 10 * k as u32
        }

        for ver in [1usize, 2, 7, 10, 32, 40] {
            let size = ver * 4 + 17;
            let n = data_codewords(ver, Ecc::Quartile);
            let data: Vec<u8> = (0..n).map(|i| ((i * 97 + ver * 13 + 3) & 0xFF) as u8).collect();
            let mut q = QrCode { version: ver, size, ecc: Ecc::Quartile, mask: 0, modules: vec![0u8; size * size] };
            let mut f = vec![0u8; size * size];
            q.draw_function_patterns(&mut f);
            let all = add_ecc_and_interleave(&data, ver, Ecc::Quartile);
            q.draw_codewords(&all, &f);

            for m in 0..8u8 {
                let mut ref_mods = q.modules.clone();
                ref_apply_mask(&mut ref_mods, size, m, &f);
                q.apply_mask(m, &f);
                assert_eq!(q.modules, ref_mods, "apply_mask mismatch ver={ver} mask={m}");
                q.write_format_modules(m);
                assert_eq!(q.penalty(), ref_penalty(&q), "penalty mismatch ver={ver} mask={m}");
                q.apply_mask(m, &f);
            }
        }
    }
}
