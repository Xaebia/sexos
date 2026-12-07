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

const fn crc32c_table() -> [u32; 256] {
    let mut t = [0u32; 256];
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
        t[i] = c;
        i += 1;
    }
    t
}

static CRC32C_TABLE: [u32; 256] = crc32c_table();

/// Raw Castagnoli CRC-32C update with caller-supplied running `crc` (no pre/post inversion;
/// used by ext4 metadata checksums).
pub fn crc32c_raw(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

/// Standard CRC-32C (Castagnoli, polynomial `0x82F6_3B78`) with pre/post inversion.
pub fn crc32c(data: &[u8]) -> u32 {
    !crc32c_raw(!0u32, data)
}

#[cfg(test)]
mod tests {
    #[test]
    fn check_values() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(!super::crc32c_raw(!0u32, b"123456789"), 0xE306_9283);
    }
}
