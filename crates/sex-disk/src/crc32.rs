// SPDX-License-Identifier: GPL-3.0-only
//! CRC-32 (IEEE 802.3 via `crc32fast`) and CRC-32C (Castagnoli, reflected `0x82F6_3B78`).

#[derive(Clone)]
pub struct Crc32(crc32fast::Hasher);

impl Crc32 {
    pub fn new() -> Self {
        Self(crc32fast::Hasher::new())
    }
    pub fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
    pub fn finish(self) -> u32 {
        self.0.finalize()
    }
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

/// IEEE 802.3 CRC-32 (polynomial `0xEDB8_8320`).
pub fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(target_arch = "aarch64", target_feature = "crc"),
    ))
))]
const fn crc32c_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(target_arch = "aarch64", target_feature = "crc"),
    ))
))]
static CRC32C_TABLES: [[u32; 256]; 8] = crc32c_tables();

#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(target_arch = "aarch64", target_feature = "crc"),
    ))
))]
fn crc32c_raw_slice_by_8(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][(lo >> 24) as usize]
            ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC32C_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
fn crc32c_raw_x86_sse42(mut crc: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u16, _mm_crc32_u32, _mm_crc32_u64, _mm_crc32_u8};
    let mut chunks = data.chunks_exact(8);
    let mut crc64 = u64::from(crc);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        // SAFETY: Compiled only when `target_arch = "x86_64"` and `target_feature = "sse4.2"`.
        crc64 = unsafe { _mm_crc32_u64(crc64, word) };
    }
    crc = crc64 as u32;
    let mut rem = chunks.remainder();
    if let Some((&[b0, b1, b2, b3], rest)) = rem.split_first_chunk::<4>() {
        // SAFETY: Compiled only when `target_arch = "x86_64"` and `target_feature = "sse4.2"`.
        crc = unsafe { _mm_crc32_u32(crc, u32::from_le_bytes([b0, b1, b2, b3])) };
        rem = rest;
    }
    if let Some((&[b0, b1], rest)) = rem.split_first_chunk::<2>() {
        // SAFETY: Compiled only when `target_arch = "x86_64"` and `target_feature = "sse4.2"`.
        crc = unsafe { _mm_crc32_u16(crc, u16::from_le_bytes([b0, b1])) };
        rem = rest;
    }
    if let Some(&b) = rem.first() {
        // SAFETY: Compiled only when `target_arch = "x86_64"` and `target_feature = "sse4.2"`.
        crc = unsafe { _mm_crc32_u8(crc, b) };
    }
    crc
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
fn crc32c_raw_aarch64(mut crc: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        // SAFETY: Compiled only when `target_arch = "aarch64"` and `target_feature = "crc"`.
        crc = unsafe { __crc32cd(crc, word) };
    }
    let mut rem = chunks.remainder();
    if let Some((&[b0, b1, b2, b3], rest)) = rem.split_first_chunk::<4>() {
        // SAFETY: Compiled only when `target_arch = "aarch64"` and `target_feature = "crc"`.
        crc = unsafe { __crc32cw(crc, u32::from_le_bytes([b0, b1, b2, b3])) };
        rem = rest;
    }
    if let Some((&[b0, b1], rest)) = rem.split_first_chunk::<2>() {
        // SAFETY: Compiled only when `target_arch = "aarch64"` and `target_feature = "crc"`.
        crc = unsafe { __crc32ch(crc, u16::from_le_bytes([b0, b1])) };
        rem = rest;
    }
    if let Some(&b) = rem.first() {
        // SAFETY: Compiled only when `target_arch = "aarch64"` and `target_feature = "crc"`.
        crc = unsafe { __crc32cb(crc, b) };
    }
    crc
}

/// Raw Castagnoli CRC-32C update with caller-supplied running `crc` (no pre/post inversion;
/// used by ext4 metadata checksums).
pub fn crc32c_raw(crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
    {
        return crc32c_raw_x86_sse42(crc, data);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    {
        return crc32c_raw_aarch64(crc, data);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(target_arch = "aarch64", target_feature = "crc"),
    )))]
    {
        crc32c_raw_slice_by_8(crc, data)
    }
}

/// Standard CRC-32C (Castagnoli, polynomial `0x82F6_3B78`) with pre/post inversion.
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_raw(!0u32, data)
}

#[cfg(test)]
mod tests {
    fn oracle_crc32c_raw(mut crc: u32, data: &[u8]) -> u32 {
        for &b in data {
            crc = super::CRC32C_TABLES[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
        crc
    }

    #[test]
    fn check_values() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(!super::crc32c_raw(!0u32, b"123456789"), 0xE306_9283);
        assert_eq!(super::crc32c(b""), 0x0000_0000);
        assert_eq!(!super::crc32c_raw_slice_by_8(!0u32, b"123456789"), 0xE306_9283);
    }

    #[test]
    fn slice_by_8_and_active_match_oracle() {
        let mut buf = [0u8; 256];
        let mut x: u32 = 0x9E37_79B9;
        for b in &mut buf {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x >> 16) as u8;
        }
        for &seed in &[0u32, !0u32, !1u32, 0x1234_5678, 0xDEAD_BEEF] {
            for len in 0..=80 {
                let want = oracle_crc32c_raw(seed, &buf[..len]);
                assert_eq!(super::crc32c_raw_slice_by_8(seed, &buf[..len]), want);
                assert_eq!(super::crc32c_raw(seed, &buf[..len]), want);
            }
            for off in 0..=16 {
                let slice = &buf[off..off + 123];
                let want = oracle_crc32c_raw(seed, slice);
                assert_eq!(super::crc32c_raw_slice_by_8(seed, slice), want);
                assert_eq!(super::crc32c_raw(seed, slice), want);
            }
        }
    }
}
