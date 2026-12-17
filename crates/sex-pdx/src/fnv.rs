//! Canonical 64-bit FNV-1a (Fowler-Noll-Vo) non-cryptographic hash.
//!
//! Single shared `no_std`, zero-allocation home for 64-bit FNV-1a across SexOS
//! (`docs/plans/lean-sexos.md` PR #4). Uses the standard IETF/FNV-1a 64-bit
//! parameters:
//! - Offset basis: `0xcbf2_9ce4_8422_2325`
//! - Prime:        `0x0000_0100_0000_01b3`

use core::hash::Hasher;

/// Standard 64-bit FNV-1a offset basis.
pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Standard 64-bit FNV-1a prime.
pub const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Extend an existing 64-bit FNV-1a state with `bytes`.
#[inline]
pub const fn fnv1a_64_extend(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
        i += 1;
    }
    hash
}

/// Compute the 64-bit FNV-1a hash of `bytes` in one shot.
#[inline]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_extend(FNV1A_OFFSET_BASIS, bytes)
}

/// Streaming 64-bit FNV-1a hasher (`no_std`, zero-alloc, `const`-friendly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    /// Create a new hasher initialized to [`FNV1A_OFFSET_BASIS`].
    #[inline]
    pub const fn new() -> Self {
        Self(FNV1A_OFFSET_BASIS)
    }

    /// Create a new hasher initialized to an explicit seed/state.
    #[inline]
    pub const fn with_seed(seed: u64) -> Self {
        Self(seed)
    }

    /// Feed a single byte into the hash state.
    #[inline]
    pub const fn write_byte(&mut self, byte: u8) {
        self.0 ^= byte as u64;
        self.0 = self.0.wrapping_mul(FNV1A_PRIME);
    }

    /// Feed a slice of bytes into the hash state.
    #[inline]
    pub const fn update(&mut self, bytes: &[u8]) {
        self.0 = fnv1a_64_extend(self.0, bytes);
    }

    /// Feed a `u16` in little-endian byte order.
    #[inline]
    pub const fn write_u16_le(&mut self, value: u16) {
        self.update(&value.to_le_bytes());
    }

    /// Feed a `u32` in little-endian byte order.
    #[inline]
    pub const fn write_u32_le(&mut self, value: u32) {
        self.update(&value.to_le_bytes());
    }

    /// Feed a `u64` in little-endian byte order.
    #[inline]
    pub const fn write_u64_le(&mut self, value: u64) {
        self.update(&value.to_le_bytes());
    }

    /// Return the current 64-bit hash value.
    #[inline]
    pub const fn finish(self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for Fnv1a64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.update(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::hash::Hasher;

    #[test]
    fn ietf_fnv1a_64_test_vectors() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(
            fnv1a_64(b"http://www.isthe.com/chongo/tech/comp/fnv/"),
            0xc6f9_daeb_559e_ef7e
        );
        assert_eq!(fnv1a_64(b"\x00"), 0xaf63_bd4c_8601_b7df);
        assert_eq!(fnv1a_64(b"\xff\x00\xab\xcd"), 0x6723_0d64_8fe4_efda);
    }

    #[test]
    fn streaming_and_extend_match_oneshot() {
        let msg = b"sexos-canonical-fnv1a-64-streaming-check";
        let expected = fnv1a_64(msg);

        let mut h = Fnv1a64::new();
        h.update(&msg[..7]);
        h.update(&msg[7..19]);
        for &b in &msg[19..] {
            h.write_byte(b);
        }
        assert_eq!(h.finish(), expected);

        let ext = fnv1a_64_extend(fnv1a_64(&msg[..11]), &msg[11..]);
        assert_eq!(ext, expected);

        let mut hasher = Fnv1a64::default();
        Hasher::write(&mut hasher, msg);
        assert_eq!(Hasher::finish(&hasher), expected);
    }

    #[test]
    fn with_seed_and_le_helpers() {
        let mut h = Fnv1a64::with_seed(FNV1A_OFFSET_BASIS);
        h.write_u16_le(0x1234);
        h.write_u32_le(0xdead_beef);
        h.write_u64_le(0x0102_0304_0506_0708);

        let mut buf = [0u8; 14];
        buf[0..2].copy_from_slice(&0x1234u16.to_le_bytes());
        buf[2..6].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        buf[6..14].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(h.finish(), fnv1a_64(&buf));
    }
}
