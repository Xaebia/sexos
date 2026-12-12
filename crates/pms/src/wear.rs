//! Suite-wide physical wear / condition model.
//!
//! `Wear` describes *how aged one particular instrument is*. It carries no DSP:
//! each engine maps the five domains onto its own physics (unison mistuning, pad
//! leaks, dead strings, cracked bronze, loose snare wires...).
//!
//! Contract every engine must honour:
//!   1. `amount == 0.0` is **bit-identical** to the calibrated engine.
//!   2. Irregularity is deterministic: the same `seed` is the same instrument, so a
//!      dead fret or a leaky pad stays on the same note every time it is played.
//!   3. No audible step when `amount` moves in real time.

/// Independent wear domains, so "old strings" and "rattly action" can be set apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum WearDomain {
    /// Mistuning: unison spread, slipping pegs, uneven temperament, loose lugs.
    Tuning = 0,
    /// Exciter: compacted felt, bald bow hair, soft reed, chipped sticks, stiff lips.
    Exciter = 1,
    /// Energy loss: dead strings, leaking pads or valves, tired heads.
    Loss = 2,
    /// Mechanical noise: key clatter, buzzes, creaks, rattling hardware.
    Noise = 3,
    /// Structure: open seams, cracked soundboards and cymbals, dents.
    Structure = 4,
}

pub const WEAR_DOMAINS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wear {
    /// Master wear: 0 = calibrated reference condition, 1 = barely playable.
    pub amount: f64,
    /// Which individual instrument this is.
    pub seed: u64,
    /// Per-domain trim, 0..2 (1 = follow the master).
    pub trim: [f64; WEAR_DOMAINS],
}

impl Default for Wear {
    fn default() -> Self {
        Self { amount: 0.0, seed: 1, trim: [1.0; WEAR_DOMAINS] }
    }
}

impl Wear {
    pub fn new(amount: f64, seed: u64) -> Self {
        Self { amount: amount.clamp(0.0, 1.0), seed, ..Self::default() }
    }

    #[inline]
    pub fn is_mint(&self) -> bool {
        self.amount <= 0.0
    }

    /// Effective wear in one domain (0..1).
    #[inline]
    pub fn level(&self, d: WearDomain) -> f64 {
        (self.amount * self.trim[d as usize]).clamp(0.0, 1.0)
    }

    /// Fixed uniform deviate in [-1, 1) for one physical part
    /// (`part`: a note, string or lug; `salt`: which property of it).
    pub fn part(&self, part: u32, salt: u32) -> f64 {
        let mut z = self
            .seed
            .wrapping_add((part as u64) << 32 | salt as u64)
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    /// Roughly Gaussian fixed deviate (sigma about 1, bounded at 3).
    pub fn part_gauss(&self, part: u32, salt: u32) -> f64 {
        let s: f64 = (0..3)
            .map(|k| self.part(part, salt.wrapping_mul(3).wrapping_add(k ^ 0x5EED_0000)))
            .sum();
        s.clamp(-3.0, 3.0)
    }

    /// Severity (0..1) of a rare localized fault (dead fret, sticking pad). About
    /// `rate` of the parts are affected at full wear, none when mint.
    pub fn fault(&self, part: u32, salt: u32, d: WearDomain, rate: f64) -> f64 {
        let p = rate * self.level(d);
        if p <= 0.0 {
            return 0.0;
        }
        let u = 0.5 * (self.part(part, salt ^ 0xFA17_0000) + 1.0);
        ((p - u) / p).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_deterministic_bounded_and_centred() {
        let w = Wear::new(0.5, 7);
        let n = 20_000u32;
        let (mut m, mut v) = (0.0, 0.0);
        for i in 0..n {
            let g = w.part_gauss(i, 3);
            assert_eq!(g, w.part_gauss(i, 3));
            assert!(w.part(i, 1).abs() <= 1.0);
            m += g;
            v += g * g;
        }
        let (m, v) = (m / n as f64, v / n as f64);
        assert!(m.abs() < 0.03 && (v - 1.0).abs() < 0.05, "mean {m} var {v}");
        assert_ne!(Wear::new(0.5, 8).part(1, 1), w.part(1, 1));
    }

    #[test]
    fn faults_scale_with_wear() {
        let count = |a: f64| {
            let w = Wear::new(a, 3);
            (0..10_000u32).filter(|&i| w.fault(i, 0, WearDomain::Loss, 0.1) > 0.0).count()
        };
        assert_eq!(count(0.0), 0);
        assert!((400..600).contains(&count(0.5)));
        assert!((900..1100).contains(&count(1.0)));
    }
}
