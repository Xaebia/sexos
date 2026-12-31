// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Deterministic stateless-friendly per-(frame, pixel, sample, dim) RNG.
//!
//! Guarantees every rendering mode (`ref32`, `uniform16`, `uniform4`, `ray_jepa_adaptive`)
//! consumes the exact same Monte Carlo sample stream for sample index `s`.

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Deterministic seed keyed by frame, pixel coordinates, and sample index.
    #[inline]
    pub fn for_sample(frame: usize, px: usize, py: usize, sample_idx: u32) -> Self {
        let mut h = splitmix64((frame as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        h = splitmix64(h ^ ((px as u64) << 16 | py as u64));
        h = splitmix64(h ^ (sample_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        Self { state: h }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.state)
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Top 24 bits mapped cleanly into [0, 1).
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub fn next_f32_2(&mut self) -> (f32, f32) {
        (self.next_f32(), self.next_f32())
    }
}
