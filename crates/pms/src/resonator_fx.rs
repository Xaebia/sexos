//! External Audio Exciter Mode: zero-allocation 28-mode physical wood-body resonator effect.
//!
//! Feeds any external mono or stereo audio signal (synth, drum, vocal, guitar) into PMS's
//! measured violin, viola, cello, bass, or classical-guitar modal body bank (`src/body.rs` /
//! `src/body_modes.rs`) with real-time damping, body-size scaling, and wet/dry mix.

use crate::body::{body_table, BodyTable, MAX_MODES};
use crate::bowed_string::InstrumentKind;
use crate::dsp::TWO_PI;

/// Physical wood-body modal preset for [`BodyResonatorFx`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyResonatorPreset {
    /// Cremonese solo violin body (28 modes, A0 ~275 Hz, B1+/B1- ~460–540 Hz).
    StradivariViolin,
    /// Solo viola body (28 modes).
    Viola,
    /// Solo cello body (28 modes).
    Cello,
    /// Double bass body (28 modes).
    DoubleBass,
    /// Classical spruce/rosewood guitar body (cello modal topology scaled to guitar A0/T1).
    ClassicalGuitar,
}

impl BodyResonatorPreset {
    fn table_and_scale(self) -> (&'static BodyTable, f64) {
        match self {
            Self::StradivariViolin => (body_table(InstrumentKind::Violin, false), 1.0),
            Self::Viola => (body_table(InstrumentKind::Viola, false), 1.0),
            Self::Cello => (body_table(InstrumentKind::Cello, false), 1.0),
            Self::DoubleBass => (body_table(InstrumentKind::Bass, false), 1.0),
            Self::ClassicalGuitar => (body_table(InstrumentKind::Cello, false), 0.68),
        }
    }
}

/// Zero-allocation external-audio modal body resonator effect.
pub struct BodyResonatorFx {
    fs: f64,
    preset: BodyResonatorPreset,
    table: &'static BodyTable,
    base_scale: f64,
    body_size: f64,
    damping: f64,
    wet_dry: f64,
    input_gain: f64,
    n: usize,
    a1: [f64; MAX_MODES],
    a2: [f64; MAX_MODES],
    cm: [[f64; 2]; MAX_MODES],
    cs: [[f64; 2]; MAX_MODES],
    w1: [f64; MAX_MODES],
    w2: [f64; MAX_MODES],
    direct: [f64; 2],
}

impl BodyResonatorFx {
    /// Create a new external-audio wood-body resonator at sample rate `fs` (Hz).
    pub fn new(fs: f64, preset: BodyResonatorPreset) -> Self {
        let fs = fs.max(8_000.0);
        let (table, base_scale) = preset.table_and_scale();
        let mut fx = Self {
            fs,
            preset,
            table,
            base_scale,
            body_size: 1.0,
            damping: 0.35,
            wet_dry: 0.75,
            input_gain: 1.0,
            n: table.modes.len().min(MAX_MODES),
            a1: [0.0; MAX_MODES],
            a2: [0.0; MAX_MODES],
            cm: [[0.0; 2]; MAX_MODES],
            cs: [[0.0; 2]; MAX_MODES],
            w1: [0.0; MAX_MODES],
            w2: [0.0; MAX_MODES],
            direct: [table.direct[0] as f64, table.direct[1] as f64],
        };
        fx.rebuild_modes();
        fx
    }

    /// Number of active resonant body modes in the current preset.
    #[inline]
    pub fn mode_count(&self) -> usize {
        self.n
    }

    /// Active wood-body preset.
    #[inline]
    pub fn preset(&self) -> BodyResonatorPreset {
        self.preset
    }

    /// Switch the wood-body preset without allocating.
    pub fn set_preset(&mut self, preset: BodyResonatorPreset) {
        if self.preset == preset {
            return;
        }
        let (table, base_scale) = preset.table_and_scale();
        self.preset = preset;
        self.table = table;
        self.base_scale = base_scale;
        self.n = table.modes.len().min(MAX_MODES);
        self.direct = [table.direct[0] as f64, table.direct[1] as f64];
        self.reset();
        self.rebuild_modes();
    }

    /// Set body damping in `0.0..=1.0` (0 = long open ring, 0.35 = natural wood, 1.0 = heavily damped).
    pub fn set_damping(&mut self, damping: f64) {
        let d = damping.clamp(0.0, 1.0);
        if (d - self.damping).abs() > 1e-6 {
            self.damping = d;
            self.rebuild_modes();
        }
    }

    #[inline]
    pub fn damping(&self) -> f64 {
        self.damping
    }

    /// Set wet/dry mix in `0.0..=1.0` (0 = pure dry pass-through, 1 = pure resonated body).
    pub fn set_wet_dry(&mut self, wet_dry: f64) {
        self.wet_dry = wet_dry.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn wet_dry(&self) -> f64 {
        self.wet_dry
    }

    /// Set body size scale in `0.5..=2.0` (larger lowers mode frequencies, smaller raises them).
    pub fn set_body_size(&mut self, size: f64) {
        let s = size.clamp(0.5, 2.0);
        if (s - self.body_size).abs() > 1e-6 {
            self.body_size = s;
            self.rebuild_modes();
        }
    }

    /// Set excitation input gain in `0.0..=4.0`.
    pub fn set_input_gain(&mut self, gain: f64) {
        self.input_gain = gain.clamp(0.0, 4.0);
    }

    /// Clear all modal filter delay states.
    pub fn reset(&mut self) {
        self.w1 = [0.0; MAX_MODES];
        self.w2 = [0.0; MAX_MODES];
    }

    fn rebuild_modes(&mut self) {
        let t = 1.0 / self.fs;
        let size = (self.base_scale * self.body_size).max(0.25);
        // Map damping 0..1 to Q multiplier: 0.0 -> 1.8x, 0.35 -> ~1.0x, 1.0 -> 0.20x
        let q_mult = (1.8 * (-1.68 * self.damping).exp()).clamp(0.20, 2.0);
        let sr_scale = 48_000.0 * t;

        for (i, md) in self.table.modes.iter().take(self.n).enumerate() {
            let f = (md.f as f64 / size).clamp(20.0, 0.45 * self.fs);
            let q = (md.q as f64 * q_mult).max(1.2);
            let alpha = std::f64::consts::PI * f / q;
            let wd = ((TWO_PI * f).powi(2) - alpha * alpha).max(1.0).sqrt();
            let r = (-alpha * t).exp();
            let (c, s) = ((wd * t).cos(), (wd * t).sin());
            self.a1[i] = -2.0 * r * c;
            self.a2[i] = r * r;
            for (dst, src) in [(&mut self.cm[i], md.m), (&mut self.cs[i], md.s)] {
                let (a, cc) = (src[0] as f64 * sr_scale, src[1] as f64 * sr_scale);
                dst[0] = a;
                dst[1] = r * (-a * c + cc * s);
            }
        }
    }

    /// Process one stereo sample pair `(in_l, in_r)` through the modal wood body.
    /// Strictly zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let dl = if in_l.is_finite() { in_l as f64 } else { 0.0 };
        let dr = if in_r.is_finite() { in_r as f64 } else { 0.0 };
        let x = 0.5 * (dl + dr) * self.input_gain;

        let (mut m, mut s) = (self.direct[0] * x, self.direct[1] * x);
        for i in 0..self.n {
            let w = x - self.a1[i] * self.w1[i] - self.a2[i] * self.w2[i];
            m += self.cm[i][0] * w + self.cm[i][1] * self.w1[i];
            s += self.cs[i][0] * w + self.cs[i][1] * self.w1[i];
            self.w2[i] = self.w1[i];
            self.w1[i] = w;
        }

        let wet_l = (m + s) * 0.5;
        let wet_r = (m - s) * 0.5;
        let w = self.wet_dry;
        let dry = 1.0 - w;
        let out_l = (dl * dry + wet_l * w).clamp(-4.0, 4.0) as f32;
        let out_r = (dr * dry + wet_r * w).clamp(-4.0, 4.0) as f32;
        (out_l, out_r)
    }

    /// Process stereo buffers in-place with zero heap allocations.
    pub fn process_block(&mut self, buf_l: &mut [f32], buf_r: &mut [f32]) {
        let len = buf_l.len().min(buf_r.len());
        for i in 0..len {
            let (ol, or) = self.process_sample(buf_l[i], buf_r[i]);
            buf_l[i] = ol;
            buf_r[i] = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impulse_rings_with_finite_wood_body_decay_and_zero_nans() {
        let fs = 48_000.0;
        let n = 4800; // 100 ms

        for preset in [
            BodyResonatorPreset::StradivariViolin,
            BodyResonatorPreset::Viola,
            BodyResonatorPreset::Cello,
            BodyResonatorPreset::DoubleBass,
            BodyResonatorPreset::ClassicalGuitar,
        ] {
            let mut fx = BodyResonatorFx::new(fs, preset);
            fx.set_wet_dry(1.0);
            fx.set_damping(0.25);
            assert!(fx.mode_count() >= 20, "{preset:?} should expose >=20 modes");

            let mut l = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];
            l[0] = 1.0;
            r[0] = 1.0;
            fx.process_block(&mut l, &mut r);

            assert!(
                l.iter().chain(&r).all(|s| s.is_finite()),
                "{preset:?} produced NaN/Inf on impulse"
            );

            let rms = |slice: &[f32]| -> f64 {
                (slice.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / slice.len() as f64).sqrt()
            };
            let early = rms(&l[16..1024]);
            let late = rms(&l[2400..4800]);
            assert!(
                early > 1e-4,
                "{preset:?} did not ring after impulse (early_rms={early})"
            );
            assert!(
                late < early,
                "{preset:?} failed to decay (early={early}, late={late})"
            );

            // Higher damping must shorten the tail
            let mut fx_damp = BodyResonatorFx::new(fs, preset);
            fx_damp.set_wet_dry(1.0);
            fx_damp.set_damping(0.95);
            let mut ld = vec![0.0_f32; n];
            let mut rd = vec![0.0_f32; n];
            ld[0] = 1.0;
            rd[0] = 1.0;
            fx_damp.process_block(&mut ld, &mut rd);
            let late_damped = rms(&ld[2400..4800]);
            assert!(
                late_damped < late,
                "{preset:?} damping did not shorten decay (late={late}, damped={late_damped})"
            );
        }

        // Pure dry pass-through check
        let mut dry_fx = BodyResonatorFx::new(fs, BodyResonatorPreset::StradivariViolin);
        dry_fx.set_wet_dry(0.0);
        let (ol, or) = dry_fx.process_sample(0.42, -0.27);
        assert!((ol - 0.42).abs() < 1e-6 && (or + 0.27).abs() < 1e-6);
    }
}
