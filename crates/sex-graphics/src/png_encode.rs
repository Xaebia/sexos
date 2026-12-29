//! Bounded, allocation-free RGB PNG writer over an immutable XRGB frame.
//! Uses zlib stored blocks; output can be streamed through a small file buffer.
const SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const IEND_CHUNK: [u8; 12] = [
    0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
];

/// Standard zlib NMAX: largest number of bytes that can be summed into Adler-32
/// accumulators without reducing modulo 65521 while strictly avoiding `u32` overflow.
const ADLER_NMAX: usize = 5552;
const ADLER_BASE: u32 = 65521;

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][n] = c;
        n += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut n = 0;
        while n < 256 {
            let prev = t[s - 1][n];
            t[s][n] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            n += 1;
        }
        s += 1;
    }
    t
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
const CRC_T: [[u32; 256]; 8] = crc_tables();

/// Update pre-inverted IEEE 802.3 CRC-32 (`init = !0`, finalize with `!crc`).
#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
#[inline]
fn crc_update(mut c: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};
    let mut chunks = data.chunks_exact(8);
    // SAFETY: `target_feature = "crc"` is enabled at compile time.
    unsafe {
        for ch in &mut chunks {
            let w = u64::from_le_bytes([
                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
            ]);
            c = __crc32d(c, w);
        }
        let mut rem = chunks.remainder();
        if rem.len() >= 4 {
            let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
            c = __crc32w(c, w);
            rem = &rem[4..];
        }
        if rem.len() >= 2 {
            let w = u16::from_le_bytes([rem[0], rem[1]]);
            c = __crc32h(c, w);
            rem = &rem[2..];
        }
        if !rem.is_empty() {
            c = __crc32b(c, rem[0]);
        }
    }
    c
}

/// Update pre-inverted IEEE 802.3 CRC-32 using portable slicing-by-8.
#[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
#[inline]
fn crc_update(mut c: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let lo = c ^ u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = CRC_T[7][(lo & 0xff) as usize]
            ^ CRC_T[6][((lo >> 8) & 0xff) as usize]
            ^ CRC_T[5][((lo >> 16) & 0xff) as usize]
            ^ CRC_T[4][(lo >> 24) as usize]
            ^ CRC_T[3][(hi & 0xff) as usize]
            ^ CRC_T[2][((hi >> 8) & 0xff) as usize]
            ^ CRC_T[1][((hi >> 16) & 0xff) as usize]
            ^ CRC_T[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC_T[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

/// Update Adler-32 accumulators `(a, b)` with deferred modulo reduction every 5552 bytes.
#[inline]
fn adler32_update(a_ref: &mut u32, b_ref: &mut u32, data: &[u8]) {
    let mut a = *a_ref;
    let mut b = *b_ref;
    for chunk in data.chunks(ADLER_NMAX) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            const W_LO: [u8; 8] = [16, 15, 14, 13, 12, 11, 10, 9];
            const W_HI: [u8; 8] = [8, 7, 6, 5, 4, 3, 2, 1];
            let mut blocks = chunk.chunks_exact(16);
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                let w_lo = vld1_u8(W_LO.as_ptr());
                let w_hi = vld1_u8(W_HI.as_ptr());
                let mut acc_w = vdupq_n_u32(0);
                for blk in &mut blocks {
                    let v = vld1q_u8(blk.as_ptr());
                    b += a * 16;
                    a += vaddlvq_u8(v) as u32;
                    let prod = vmlal_u8(vmull_u8(vget_low_u8(v), w_lo), vget_high_u8(v), w_hi);
                    acc_w = vpadalq_u16(acc_w, prod);
                }
                b += vaddvq_u32(acc_w);
            }
            for &byte in blocks.remainder() {
                a += byte as u32;
                b += a;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let mut blocks = chunk.chunks_exact(8);
            for blk in &mut blocks {
                a += blk[0] as u32; b += a;
                a += blk[1] as u32; b += a;
                a += blk[2] as u32; b += a;
                a += blk[3] as u32; b += a;
                a += blk[4] as u32; b += a;
                a += blk[5] as u32; b += a;
                a += blk[6] as u32; b += a;
                a += blk[7] as u32; b += a;
            }
            for &byte in blocks.remainder() {
                a += byte as u32;
                b += a;
            }
        }
        a %= ADLER_BASE;
        b %= ADLER_BASE;
    }
    *a_ref = a;
    *b_ref = b;
}

trait PixelSource {
    fn get(&mut self, idx: usize) -> u32;
    fn write_rgb_bulk(&mut self, start: usize, count: usize, dst: &mut [u8]);
}

struct SliceSource<'a>(&'a [u32]);

impl PixelSource for SliceSource<'_> {
    #[inline(always)]
    fn get(&mut self, idx: usize) -> u32 {
        self.0[idx]
    }
    #[inline]
    fn write_rgb_bulk(&mut self, start: usize, count: usize, dst: &mut [u8]) {
        let src = &self.0[start..start + count];
        #[allow(unused_mut)]
        let mut i = 0;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{uint8x8x3_t, vld4_u8, vst3_u8};
            // SAFETY: `target_feature = "neon"` enabled; bounds checked by `i + 8 <= count`
            // and `dst.len() == count * 3`.
            unsafe {
                let sptr = src.as_ptr() as *const u8;
                let dptr = dst.as_mut_ptr();
                while i + 8 <= count {
                    let p = vld4_u8(sptr.add(i * 4));
                    vst3_u8(dptr.add(i * 3), uint8x8x3_t(p.2, p.1, p.0));
                    i += 8;
                }
            }
        }
        for (&px, out_px) in src[i..].iter().zip(dst[i * 3..].chunks_exact_mut(3)) {
            out_px[0] = (px >> 16) as u8;
            out_px[1] = (px >> 8) as u8;
            out_px[2] = px as u8;
        }
    }
}

struct FnSource<F>(F);

impl<F: FnMut(usize) -> u32> PixelSource for FnSource<F> {
    #[inline(always)]
    fn get(&mut self, idx: usize) -> u32 {
        (self.0)(idx)
    }
    #[inline]
    fn write_rgb_bulk(&mut self, start: usize, count: usize, dst: &mut [u8]) {
        for (i, out_px) in dst[..count * 3].chunks_exact_mut(3).enumerate() {
            let px = (self.0)(start + i);
            out_px[0] = (px >> 16) as u8;
            out_px[1] = (px >> 8) as u8;
            out_px[2] = px as u8;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Geometry,
    Pixels,
    Overflow,
}

/// Contains counters only; no source pointer or borrowed slice crosses a turn.
pub struct Encoder {
    width: usize,
    pixels: usize,
    px_idx: usize,
    col_left: usize,
    at_filter: bool,
    ch: u8,
    cached: u32,
    raw: usize,
    raw_at: usize,
    block_left: usize,
    phase: u8,
    head: [u8; 40],
    at: usize,
    end: usize,
    crc: u32,
    a: u32,
    b: u32,
    total: usize,
    written: usize,
}

impl Encoder {
    pub fn new(width: usize, height: usize) -> Result<Self, Error> {
        if width == 0 || height == 0 || width > u32::MAX as usize || height > u32::MAX as usize {
            return Err(Error::Geometry);
        }
        let pixels = width.checked_mul(height).ok_or(Error::Overflow)?;
        let raw = width
            .checked_mul(3)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(height))
            .ok_or(Error::Overflow)?;
        let blocks = raw.checked_add(65534).ok_or(Error::Overflow)? / 65535;
        let idat = blocks
            .checked_mul(5)
            .and_then(|n| n.checked_add(raw))
            .and_then(|n| n.checked_add(6))
            .ok_or(Error::Overflow)?;
        if idat > u32::MAX as usize {
            return Err(Error::Overflow);
        }
        let mut head = [0; 40];
        head[..8].copy_from_slice(&SIGNATURE);
        head[8..12].copy_from_slice(&13u32.to_be_bytes());
        head[12..16].copy_from_slice(b"IHDR");
        head[16..20].copy_from_slice(&(width as u32).to_be_bytes());
        head[20..24].copy_from_slice(&(height as u32).to_be_bytes());
        head[24] = 8;
        head[25] = 2;
        let checksum = !crc_update(!0, &head[12..29]);
        head[29..33].copy_from_slice(&checksum.to_be_bytes());
        head[33..37].copy_from_slice(&(idat as u32).to_be_bytes());
        // The final 'T' is emitted by the next phase to keep a tiny fixed prefix.
        head[37..40].copy_from_slice(b"IDA");
        Ok(Self {
            width,
            pixels,
            px_idx: 0,
            col_left: width,
            at_filter: true,
            ch: 0,
            cached: 0,
            raw,
            raw_at: 0,
            block_left: 0,
            phase: 0,
            head,
            at: 0,
            end: 40,
            crc: !0,
            a: 1,
            b: 0,
            total: idat.checked_add(57).ok_or(Error::Overflow)?,
            written: 0,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.total
    }

    pub fn done(&self) -> bool {
        self.phase == 8
    }

    #[inline]
    fn prefix(&mut self, bytes: &[u8], phase: u8) {
        self.head[..bytes.len()].copy_from_slice(bytes);
        self.at = 0;
        self.end = bytes.len();
        self.phase = phase;
    }

    fn fill_core(
        &mut self,
        length: usize,
        src: &mut impl PixelSource,
        out: &mut [u8],
    ) -> Result<usize, Error> {
        if length != self.pixels {
            return Err(Error::Pixels);
        }
        let mut n = 0;
        while n < out.len() {
            match self.phase {
                0 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[self.at..self.at + k]);
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.crc = crc_update(!0, b"IDAT");
                        self.prefix(&[b'T', 0x78, 0x01], 1);
                    }
                }
                1 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let old_at = self.at;
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[old_at..old_at + k]);
                        // Byte 0 ('T') is already hashed as part of b"IDAT"; bytes 1..3 are zlib header.
                        let crc_skip = 1usize.saturating_sub(old_at);
                        if crc_skip < k {
                            self.crc = crc_update(self.crc, &out[n + crc_skip..n + k]);
                        }
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.phase = 2;
                    }
                }
                2 => {
                    if self.raw_at == self.raw {
                        let adler = (self.b << 16) | self.a;
                        self.prefix(&adler.to_be_bytes(), 5);
                        continue;
                    }
                    let raw_rem = self.raw - self.raw_at;
                    let block_len = raw_rem.min(65535) as u16;
                    self.block_left = block_len as usize;
                    let l = block_len.to_le_bytes();
                    let neg = (!block_len).to_le_bytes();
                    self.prefix(
                        &[(raw_rem <= 65535) as u8, l[0], l[1], neg[0], neg[1]],
                        3,
                    );
                }
                3 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[self.at..self.at + k]);
                        self.crc = crc_update(self.crc, &out[n..n + k]);
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.phase = 4;
                    }
                }
                4 => {
                    if self.block_left == 0 {
                        self.phase = 2;
                        continue;
                    }
                    let mut avail = (out.len() - n).min(self.block_left);
                    let span_start = n;
                    while avail > 0 {
                        if self.at_filter {
                            out[n] = 0;
                            n += 1;
                            avail -= 1;
                            self.at_filter = false;
                            self.col_left = self.width;
                            self.ch = 0;
                            continue;
                        }
                        if self.ch != 0 {
                            if self.ch == 1 {
                                out[n] = (self.cached >> 8) as u8;
                                n += 1;
                                avail -= 1;
                                self.ch = 2;
                            }
                            if avail > 0 && self.ch == 2 {
                                out[n] = self.cached as u8;
                                n += 1;
                                avail -= 1;
                                self.ch = 0;
                                if self.col_left == 0 {
                                    self.at_filter = true;
                                }
                            }
                            continue;
                        }
                        let full = (avail / 3).min(self.col_left);
                        if full > 0 {
                            let bytes = full * 3;
                            src.write_rgb_bulk(self.px_idx, full, &mut out[n..n + bytes]);
                            self.px_idx += full;
                            self.col_left -= full;
                            n += bytes;
                            avail -= bytes;
                            if self.col_left == 0 {
                                self.at_filter = true;
                            }
                        } else {
                            // 1 or 2 bytes remain in current output/block chunk before next pixel ends.
                            self.cached = src.get(self.px_idx);
                            self.px_idx += 1;
                            self.col_left -= 1;
                            out[n] = (self.cached >> 16) as u8;
                            n += 1;
                            avail -= 1;
                            self.ch = 1;
                            if avail > 0 {
                                out[n] = (self.cached >> 8) as u8;
                                n += 1;
                                avail -= 1;
                                self.ch = 2;
                            }
                        }
                    }
                    let wrote = n - span_start;
                    self.raw_at += wrote;
                    self.block_left -= wrote;
                    let span = &out[span_start..n];
                    adler32_update(&mut self.a, &mut self.b, span);
                    self.crc = crc_update(self.crc, span);
                    if self.block_left == 0 {
                        self.phase = 2;
                    }
                }
                5 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[self.at..self.at + k]);
                        self.crc = crc_update(self.crc, &out[n..n + k]);
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.prefix(&(!self.crc).to_be_bytes(), 6);
                    }
                }
                6 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[self.at..self.at + k]);
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.prefix(&IEND_CHUNK, 7);
                    }
                }
                7 => {
                    let rem = self.end - self.at;
                    if rem > 0 {
                        let k = rem.min(out.len() - n);
                        out[n..n + k].copy_from_slice(&self.head[self.at..self.at + k]);
                        self.at += k;
                        n += k;
                    }
                    if self.at == self.end {
                        self.phase = 8;
                    }
                }
                _ => break,
            }
        }
        self.written = self.written.checked_add(n).ok_or(Error::Overflow)?;
        if self.phase == 8 && self.written != self.total {
            return Err(Error::Overflow);
        }
        Ok(n)
    }

    /// Caller guarantees the same immutable frame for all calls. Short output
    /// buffers are valid, including boundaries inside a chunk CRC or block header.
    pub fn fill(&mut self, pixels: &[u32], out: &mut [u8]) -> Result<usize, Error> {
        let mut src = SliceSource(pixels);
        self.fill_core(pixels.len(), &mut src, out)
    }

    /// Stream from a bounded reader, without borrowing shared backing as a slice.
    pub fn fill_with(
        &mut self,
        length: usize,
        pixel: impl FnMut(usize) -> u32,
        out: &mut [u8],
    ) -> Result<usize, Error> {
        let mut src = FnSource(pixel);
        self.fill_core(length, &mut src, out)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    fn encoded(w: usize, h: usize, chunk: usize) -> std::vec::Vec<u8> {
        let p = std::vec![0x123456;w*h];
        let mut e = Encoder::new(w, h).unwrap();
        let mut out = std::vec::Vec::new();
        let mut b = std::vec![0;chunk];
        loop {
            let n = e.fill(&p, &mut b).unwrap();
            out.extend_from_slice(&b[..n]);
            if n == 0 {
                break;
            }
        }
        assert_eq!(out.len(), e.total_bytes());
        out
    }
    #[test]
    fn chunk_boundaries() {
        for chunk in [1, 2, 3, 4, 7, 31, 64, 65535] {
            assert_eq!(encoded(129, 173, chunk), encoded(129, 173, 100003));
        }
    }
    #[test]
    fn geometry_and_pixel_lengths() {
        assert!(Encoder::new(0, 1).is_err());
        assert!(Encoder::new(usize::MAX, 2).is_err());
        assert_eq!(
            Encoder::new(2, 1).unwrap().fill(&[0], &mut [0; 20]),
            Err(Error::Pixels)
        );
    }
    #[test]
    fn one_pixel_golden() {
        let b = encoded(1, 1, 1);
        assert_eq!(&b[..8], &SIGNATURE);
        assert_eq!(&b[16..24], &[0, 0, 0, 1, 0, 0, 0, 1]);
        assert_eq!(
            b.as_slice(),
            &[
                137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0,
                1, 8, 2, 0, 0, 0, 144, 119, 83, 222, 0, 0, 0, 15, 73, 68, 65, 84, 120, 1, 1, 4, 0,
                251, 255, 0, 18, 52, 86, 0, 248, 0, 157, 248, 215, 100, 140, 0, 0, 0, 0, 73, 69,
                78, 68, 174, 66, 96, 130
            ]
        );
    }
}
