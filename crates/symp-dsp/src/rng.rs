//! Deterministic xoshiro128++ PRNG for rosin noise and micro-variations.
//! Never calls OS entropy — guarantees bit-identical replay on macOS and SexOS.

#[derive(Debug, Clone, Copy)]
pub struct DetRng {
    s: [u32; 4],
}

impl DetRng {
    pub const fn new(seed: u64) -> Self {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        Self {
            s: [
                lo ^ 0x9E37_79B9,
                hi ^ 0x85EB_CA6B,
                lo.wrapping_mul(0xC2B2_AE35) ^ 0x27D4_EB2F,
                hi.wrapping_mul(0x1656_67B1) ^ 0x6C07_8965,
            ],
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(7)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 9;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(11);
        result
    }

    /// Uniform float in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_bipolar(&mut self) -> f32 {
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 8_388_608.0); // [0, 2)
        u - 1.0
    }
}
