//! Standard 64-bit FNV-1a hash (`no_std`, zero-alloc, `const`-friendly).

pub const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const PRIME: u64 = 0x0000_0100_0000_01b3;

/// Streaming 64-bit FNV-1a hasher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    pub const fn new() -> Self {
        Self(OFFSET_BASIS)
    }

    pub const fn from_state(state: u64) -> Self {
        Self(state)
    }

    #[inline]
    pub const fn step(state: u64, byte: u8) -> u64 {
        (state ^ byte as u64).wrapping_mul(PRIME)
    }

    #[inline]
    pub fn update_byte(&mut self, byte: u8) {
        self.0 = Self::step(self.0, byte);
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = Self::step(self.0, b);
        }
    }

    #[inline]
    pub const fn finish(self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

/// One-shot 64-bit FNV-1a hash over `bytes`.
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = OFFSET_BASIS;
    let mut i = 0;
    while i < bytes.len() {
        h = Fnv1a64::step(h, bytes[i]);
        i += 1;
    }
    h
}

/// One-shot 64-bit FNV-1a hash over `words` encoded as little-endian bytes.
pub const fn fnv1a64_u32_le(words: &[u32]) -> u64 {
    let mut h = OFFSET_BASIS;
    let mut i = 0;
    while i < words.len() {
        let b = words[i].to_le_bytes();
        h = Fnv1a64::step(h, b[0]);
        h = Fnv1a64::step(h, b[1]);
        h = Fnv1a64::step(h, b[2]);
        h = Fnv1a64::step(h, b[3]);
        i += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ietf_fnv1a64_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);

        let mut h = Fnv1a64::new();
        h.update(b"foo");
        h.update(b"bar");
        assert_eq!(h.finish(), 0x8594_4171_f739_67e8);

        assert_eq!(fnv1a64_u32_le(&[0x0403_0201]), fnv1a64(&[1, 2, 3, 4]));
    }
}
