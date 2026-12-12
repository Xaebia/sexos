//! Chromaphone / Physical-Audio-Class Bidirectional Coupled Modal Resonator (`CoupledResonator`).
//!
//! Zero-allocation pure-Rust physical model coupling two distinct acoustic resonators:
//! - **Exciter**: Hertzian mallet contact impulse, filtered air/scrape noise burst, or stick-slip
//!   bow friction.
//! - **Resonator A** (`8` modes): Primary struck/plucked/bowed bar, stiff string, or drum membrane
//!   with velocity-dependent nonlinear tension pitch-glide bloom (`pitch_bloom`).
//! - **Resonator B** (`16` modes): Secondary radiating wood/metal plate or cavity resonator.
//! - **Bidirectional Bridge Coupler** (`coupling: f32` in `0.0..=1.0`): Exchanges velocity/force
//!   energy symmetrically (`A -> B` and `B -> A`) every sample with passive energy-conserving
//!   damping so the coupled system is unconditionally stable, finite, and bounded.

use crate::dsp::TWO_PI;

pub const RESONATOR_A_MODES: usize = 8;
pub const RESONATOR_B_MODES: usize = 16;

/// Physical excitation mechanism driving Resonator A.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExciterType {
    /// Nonlinear Hertzian mallet contact pulse (stiff/soft felt, wood, or metal).
    Mallet,
    /// Filtered impulsive noise burst (plectrum scrape, air jet, brush).
    NoiseBurst,
    /// Continuous Helmholtz stick-slip bow friction.
    BowFriction,
}

/// Primary Resonator A geometry (8-mode modal ratio table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResonatorAKind {
    /// Free-free stiff marimba/vibraphone bar (`1.0, 2.756, 5.404, ...`).
    StiffBar,
    /// Slightly inharmonic taut string (`n * sqrt(1 + B*n^2)`).
    StiffString,
    /// Circular tensioned drum membrane (Bessel J_mn zeros).
    Membrane,
}

/// Secondary Resonator B geometry (16-mode radiating plate/cavity table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResonatorBKind {
    /// Spruce/maple soundboard wood plate.
    WoodPlate,
    /// Resonant bronze/steel metal plate.
    MetalPlate,
    /// Air cavity / marimba resonator tube + body box.
    AcousticCavity,
}

impl ResonatorAKind {
    fn mode_ratios(self) -> [f64; RESONATOR_A_MODES] {
        match self {
            Self::StiffBar => [1.0, 2.756, 5.404, 8.933, 13.344, 18.64, 24.81, 31.86],
            Self::StiffString => [1.0, 2.004, 3.016, 4.038, 5.074, 6.126, 7.196, 8.288],
            Self::Membrane => [1.0, 1.593, 2.136, 2.295, 2.653, 2.917, 3.155, 3.500],
        }
    }

    fn mode_t60_scales(self) -> [f64; RESONATOR_A_MODES] {
        match self {
            Self::StiffBar => [1.0, 0.72, 0.48, 0.32, 0.22, 0.15, 0.10, 0.07],
            Self::StiffString => [1.0, 0.85, 0.70, 0.56, 0.44, 0.34, 0.26, 0.20],
            Self::Membrane => [1.0, 0.78, 0.62, 0.55, 0.42, 0.34, 0.28, 0.22],
        }
    }
}

impl ResonatorBKind {
    /// 16-mode frequencies (Hz) at nominal body scale 1.0.
    fn base_freqs_hz(self) -> [f64; RESONATOR_B_MODES] {
        match self {
            Self::WoodPlate => [
                196.0, 278.0, 355.0, 462.0, 534.0, 685.0, 812.0, 990.0,
                1180.0, 1420.0, 1690.0, 2050.0, 2480.0, 2960.0, 3540.0, 4280.0,
            ],
            Self::MetalPlate => [
                245.0, 392.0, 588.0, 741.0, 968.0, 1235.0, 1510.0, 1875.0,
                2290.0, 2740.0, 3260.0, 3890.0, 4560.0, 5320.0, 6180.0, 7120.0,
            ],
            Self::AcousticCavity => [
                112.0, 224.0, 338.0, 452.0, 580.0, 720.0, 890.0, 1080.0,
                1310.0, 1590.0, 1920.0, 2310.0, 2780.0, 3320.0, 3950.0, 4680.0,
            ],
        }
    }

    fn base_qs(self) -> [f64; RESONATOR_B_MODES] {
        match self {
            Self::WoodPlate => [
                26.0, 32.0, 36.0, 42.0, 38.0, 40.0, 35.0, 32.0,
                30.0, 28.0, 26.0, 24.0, 22.0, 20.0, 18.0, 16.0,
            ],
            Self::MetalPlate => [
                95.0, 110.0, 120.0, 115.0, 105.0, 98.0, 92.0, 85.0,
                78.0, 72.0, 66.0, 60.0, 55.0, 50.0, 45.0, 40.0,
            ],
            Self::AcousticCavity => [
                45.0, 42.0, 38.0, 35.0, 32.0, 30.0, 28.0, 26.0,
                24.0, 22.0, 20.0, 18.0, 16.0, 15.0, 14.0, 12.0,
            ],
        }
    }
}

/// Damped 2nd-order complex modal oscillator (zero trig in hot loop when stationary).
#[derive(Clone, Copy, Default)]
struct ModeOsc {
    re: f64,
    im: f64,
    cos_w: f64,
    sin_w: f64,
    decay: f64,
    base_hz: f64,
    gain: f64,
    pan: f64,
}

impl ModeOsc {
    #[inline]
    fn configure(&mut self, fs: f64, freq_hz: f64, t60_s: f64, gain: f64, pan: f64) {
        let f = freq_hz.clamp(25.0, fs * 0.44);
        self.base_hz = f;
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
        self.decay = (-6.907755 / (t60_s.max(0.015) * fs)).exp();
        self.gain = gain;
        self.pan = pan;
    }

    #[inline]
    fn retune(&mut self, fs: f64, freq_mult: f64) {
        let f = (self.base_hz * freq_mult).clamp(25.0, fs * 0.44);
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
    }

    #[inline]
    fn reset(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
    }

    #[inline]
    fn tick(&mut self, force: f64) -> f64 {
        let re_in = self.re + force * self.gain;
        let nr = (re_in * self.cos_w - self.im * self.sin_w) * self.decay;
        let ni = (re_in * self.sin_w + self.im * self.cos_w) * self.decay;
        // Flush denormals
        self.re = if nr.abs() < 1e-18 { 0.0 } else { nr };
        self.im = if ni.abs() < 1e-18 { 0.0 } else { ni };
        self.im
    }

    #[inline]
    fn energy(&self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Zero-allocation bidirectional Resonator-A <-> Resonator-B physical coupler.
pub struct CoupledResonator {
    fs: f64,
    exciter: ExciterType,
    kind_a: ResonatorAKind,
    kind_b: ResonatorBKind,
    base_hz: f64,
    t60_a: f64,
    damping_b: f64,
    /// Adjustable bidirectional bridge stiffness (`0.0..=1.0`).
    coupling: f32,
    /// Stereo output balance between Resonator A (`0.0`) and Resonator B (`1.0`).
    ab_mix: f32,
    /// Nonlinear velocity-dependent tension pitch-bloom depth in semitones (`0.0..=4.0`).
    pitch_bloom_depth: f64,
    pitch_bloom_st: f64,
    pitch_bloom_decay: f64,
    bloom_countdown: usize,

    // Resonator A (8 modes) & Resonator B (16 modes)
    modes_a: [ModeOsc; RESONATOR_A_MODES],
    modes_b: [ModeOsc; RESONATOR_B_MODES],
    last_a_out: f64,
    last_b_out: f64,

    // Exciter state (Mallet pulse / NoiseBurst / BowFriction)
    exc_pos: usize,
    exc_len: usize,
    exc_amp: f64,
    bow_active: bool,
    bow_vel: f64,
    bow_force: f64,
    rng_state: u64,
}

impl CoupledResonator {
    /// Create a new bidirectional coupled resonator at sample rate `fs` (Hz).
    pub fn new(
        fs: f64,
        exciter: ExciterType,
        kind_a: ResonatorAKind,
        kind_b: ResonatorBKind,
    ) -> Self {
        let fs = fs.max(8_000.0);
        let mut r = Self {
            fs,
            exciter,
            kind_a,
            kind_b,
            base_hz: 220.0,
            t60_a: 1.4,
            damping_b: 0.35,
            coupling: 0.35,
            ab_mix: 0.5,
            pitch_bloom_depth: 1.2,
            pitch_bloom_st: 0.0,
            pitch_bloom_decay: (-1.0 / (0.045 * fs)).exp(),
            bloom_countdown: 0,
            modes_a: [ModeOsc::default(); RESONATOR_A_MODES],
            modes_b: [ModeOsc::default(); RESONATOR_B_MODES],
            last_a_out: 0.0,
            last_b_out: 0.0,
            exc_pos: 0,
            exc_len: 0,
            exc_amp: 0.0,
            bow_active: false,
            bow_vel: 0.0,
            bow_force: 0.0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        };
        r.configure_a(220.0);
        r.configure_b();
        r
    }

    #[inline]
    fn next_noise(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f64 / (1u64 << 52) as f64) * 2.0 - 1.0
    }

    fn configure_a(&mut self, freq_hz: f64) {
        self.base_hz = freq_hz.clamp(30.0, self.fs * 0.25);
        let ratios = self.kind_a.mode_ratios();
        let t60s = self.kind_a.mode_t60_scales();
        for m in 0..RESONATOR_A_MODES {
            let f = self.base_hz * ratios[m];
            let gain = if f < self.fs * 0.42 {
                1.0 / (1.0 + 0.55 * m as f64)
            } else {
                0.0
            };
            let pan = if m % 2 == 0 { -0.22 } else { 0.22 };
            self.modes_a[m].configure(self.fs, f, self.t60_a * t60s[m], gain, pan);
        }
    }

    fn configure_b(&mut self) {
        let freqs = self.kind_b.base_freqs_hz();
        let qs = self.kind_b.base_qs();
        let q_mult = (1.6 * (-1.5 * self.damping_b).exp()).clamp(0.25, 2.0);
        for m in 0..RESONATOR_B_MODES {
            let f = freqs[m];
            let q = (qs[m] * q_mult).max(2.0);
            let t60 = (2.2 * q / f.max(40.0)).clamp(0.03, 3.0);
            let gain = (0.38 / (1.0 + 0.14 * m as f64)).min(0.45);
            let pan = ((m as f64 / (RESONATOR_B_MODES - 1) as f64) * 2.0 - 1.0) * 0.65;
            self.modes_b[m].configure(self.fs, f, t60, gain, pan);
        }
    }

    /// Set bidirectional bridge coupling stiffness in `0.0..=1.0`.
    pub fn set_coupling(&mut self, coupling: f32) {
        self.coupling = coupling.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn coupling(&self) -> f32 {
        self.coupling
    }

    /// Set A/B output mix (`0.0` = Resonator A only, `1.0` = Resonator B only).
    pub fn set_ab_mix(&mut self, mix: f32) {
        self.ab_mix = mix.clamp(0.0, 1.0);
    }

    /// Set Resonator A decay T60 (seconds) and Resonator B damping (`0.0..=1.0`).
    pub fn set_decay(&mut self, t60_a_sec: f64, damping_b: f64) {
        self.t60_a = t60_a_sec.clamp(0.05, 8.0);
        self.damping_b = damping_b.clamp(0.0, 1.0);
        self.configure_a(self.base_hz);
        self.configure_b();
    }

    /// Set nonlinear velocity-dependent pitch-bloom depth (semitones, `0.0..=4.0`).
    pub fn set_pitch_bloom_depth(&mut self, semitones: f64) {
        self.pitch_bloom_depth = semitones.clamp(0.0, 4.0);
    }

    /// Current instantaneous tension pitch-bloom offset in semitones.
    #[inline]
    pub fn current_pitch_bloom_st(&self) -> f64 {
        self.pitch_bloom_st
    }

    /// Current modal energy stored in Resonator A.
    pub fn energy_a(&self) -> f64 {
        self.modes_a.iter().map(ModeOsc::energy).sum()
    }

    /// Current modal energy stored in Resonator B.
    pub fn energy_b(&self) -> f64 {
        self.modes_b.iter().map(ModeOsc::energy).sum()
    }

    /// Clear all resonator and exciter states.
    pub fn reset(&mut self) {
        for m in &mut self.modes_a {
            m.reset();
        }
        for m in &mut self.modes_b {
            m.reset();
        }
        self.last_a_out = 0.0;
        self.last_b_out = 0.0;
        self.exc_pos = 0;
        self.exc_len = 0;
        self.exc_amp = 0.0;
        self.bow_active = false;
        self.pitch_bloom_st = 0.0;
    }

    /// Strike / excite Resonator A at `freq_hz` with velocity `0.0..=1.0`.
    pub fn strike(&mut self, freq_hz: f64, velocity: f32) {
        let vel = (velocity as f64).clamp(0.02, 1.0);
        self.configure_a(freq_hz);

        // Velocity-dependent nonlinear tension pitch-glide bloom (harder strike -> stronger stretch)
        self.pitch_bloom_st = self.pitch_bloom_depth * vel * vel;
        self.bloom_countdown = 0;
        if self.pitch_bloom_st > 1e-4 {
            let mult = (self.pitch_bloom_st / 12.0).exp2();
            for m in &mut self.modes_a {
                m.retune(self.fs, mult);
            }
        }

        match self.exciter {
            ExciterType::Mallet => {
                // Hertzian contact duration shrinks with velocity (~1.2..4.0 ms)
                let contact_s = 0.0040 - 0.0028 * vel;
                self.exc_len = (contact_s * self.fs).round().max(4.0) as usize;
                self.exc_pos = 0;
                self.exc_amp = vel * 0.85;
                self.bow_active = false;
            }
            ExciterType::NoiseBurst => {
                let burst_s = 0.008 + 0.010 * (1.0 - vel);
                self.exc_len = (burst_s * self.fs).round().max(8.0) as usize;
                self.exc_pos = 0;
                self.exc_amp = vel * 0.65;
                self.bow_active = false;
            }
            ExciterType::BowFriction => {
                self.bow_active = true;
                self.bow_vel = 0.15 + 0.55 * vel;
                self.bow_force = 0.20 + 0.65 * vel;
                self.exc_len = 0;
                self.exc_pos = 0;
            }
        }
    }

    /// Release continuous bow excitation (if using `ExciterType::BowFriction`).
    pub fn release_bow(&mut self) {
        self.bow_active = false;
    }

    /// Advance one sample, returning `(out_l, out_r)`. Strictly zero heap allocations.
    #[inline]
    pub fn tick(&mut self) -> (f32, f32) {
        // Update nonlinear pitch-bloom decay at control rate (every 16 samples)
        if self.pitch_bloom_st > 1e-4 {
            self.pitch_bloom_st *= self.pitch_bloom_decay;
            if self.bloom_countdown == 0 {
                self.bloom_countdown = 16;
                let mult = (self.pitch_bloom_st / 12.0).exp2();
                for m in &mut self.modes_a {
                    m.retune(self.fs, mult);
                }
            } else {
                self.bloom_countdown -= 1;
            }
        } else if self.pitch_bloom_st != 0.0 {
            self.pitch_bloom_st = 0.0;
            for m in &mut self.modes_a {
                m.retune(self.fs, 1.0);
            }
        }

        // 1. Exciter force into Resonator A
        let exc_force = match self.exciter {
            ExciterType::Mallet => {
                if self.exc_pos < self.exc_len {
                    let phase = (self.exc_pos as f64 + 0.5) / self.exc_len as f64;
                    self.exc_pos += 1;
                    // Hertzian half-sine^1.5 contact pulse
                    let s = (std::f64::consts::PI * phase).sin().max(0.0);
                    self.exc_amp * s * s.sqrt() * 0.18
                } else {
                    0.0
                }
            }
            ExciterType::NoiseBurst => {
                if self.exc_pos < self.exc_len {
                    let phase = (self.exc_pos as f64 + 0.5) / self.exc_len as f64;
                    self.exc_pos += 1;
                    let win = (std::f64::consts::PI * phase).sin();
                    self.exc_amp * win * self.next_noise() * 0.22
                } else {
                    0.0
                }
            }
            ExciterType::BowFriction => {
                if self.bow_active {
                    let dv = self.bow_vel - self.last_a_out;
                    // Smooth stick-slip Helmholtz friction curve
                    let mu = (dv * 4.5).tanh() * (-0.35 * dv.abs()).exp();
                    self.bow_force * mu * 0.035
                } else {
                    0.0
                }
            }
        };

        // 2. Passive bidirectional bridge coupling between Resonator A and Resonator B
        // Soft-limited bridge stiffness guarantees unconditional stability across all coupling values.
        let k = (self.coupling as f64) * 0.045;
        let force_b_to_a = k * (self.last_b_out - self.last_a_out);
        let force_a_to_b = k * (self.last_a_out - self.last_b_out);

        let drive_a = exc_force + force_b_to_a;
        let drive_b = force_a_to_b;

        // 3. Step Resonator A (8 modes)
        let mut a_mono = 0.0;
        let mut a_l = 0.0;
        let mut a_r = 0.0;
        for m in 0..RESONATOR_A_MODES {
            let y = self.modes_a[m].tick(drive_a);
            a_mono += y;
            let p = self.modes_a[m].pan;
            a_l += y * (0.7071 * (1.0 - p));
            a_r += y * (0.7071 * (1.0 + p));
        }

        // 4. Step Resonator B (16 modes)
        let mut b_mono = 0.0;
        let mut b_l = 0.0;
        let mut b_r = 0.0;
        for m in 0..RESONATOR_B_MODES {
            let y = self.modes_b[m].tick(drive_b);
            b_mono += y;
            let p = self.modes_b[m].pan;
            b_l += y * (0.7071 * (1.0 - p));
            b_r += y * (0.7071 * (1.0 + p));
        }

        self.last_a_out = (a_mono * 0.25).tanh();
        self.last_b_out = (b_mono * 0.25).tanh();

        let mix = self.ab_mix as f64;
        let out_l = ((a_l * (1.0 - mix) + b_l * mix) * 0.45).tanh() as f32;
        let out_r = ((a_r * (1.0 - mix) + b_r * mix) * 0.45).tanh() as f32;
        (out_l, out_r)
    }

    /// Render a stereo block in-place with zero heap allocations.
    pub fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        for i in 0..len {
            let (l, r) = self.tick();
            out_l[i] = l;
            out_r[i] = r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_transfers_from_a_to_b_when_coupled() {
        let fs = 48_000.0;

        // Uncoupled: Resonator B must remain silent (zero energy)
        let mut uncoupled = CoupledResonator::new(
            fs,
            ExciterType::Mallet,
            ResonatorAKind::StiffBar,
            ResonatorBKind::WoodPlate,
        );
        uncoupled.set_coupling(0.0);
        uncoupled.strike(261.63, 0.9);
        for _ in 0..2400 {
            let _ = uncoupled.tick();
        }
        assert!(
            uncoupled.energy_a() > 1e-4,
            "Resonator A should ring after strike"
        );
        assert!(
            uncoupled.energy_b() < 1e-12,
            "Uncoupled Resonator B should stay silent, got {}",
            uncoupled.energy_b()
        );

        // Coupled: Energy transfers from A -> B
        let mut coupled = CoupledResonator::new(
            fs,
            ExciterType::Mallet,
            ResonatorAKind::StiffBar,
            ResonatorBKind::WoodPlate,
        );
        coupled.set_coupling(0.65);
        coupled.strike(261.63, 0.9);
        let mut peak_b_energy = 0.0_f64;
        for _ in 0..4800 {
            let (l, r) = coupled.tick();
            assert!(l.is_finite() && r.is_finite());
            peak_b_energy = peak_b_energy.max(coupled.energy_b());
        }
        assert!(
            peak_b_energy > 1e-4,
            "Coupled Resonator B should receive energy from Resonator A (peak_b={peak_b_energy})"
        );
    }

    #[test]
    fn pitch_bloom_scales_with_strike_velocity_and_decays_cleanly() {
        let fs = 48_000.0;
        let mut soft = CoupledResonator::new(
            fs,
            ExciterType::Mallet,
            ResonatorAKind::Membrane,
            ResonatorBKind::AcousticCavity,
        );
        let mut hard = CoupledResonator::new(
            fs,
            ExciterType::Mallet,
            ResonatorAKind::Membrane,
            ResonatorBKind::AcousticCavity,
        );
        soft.set_pitch_bloom_depth(2.0);
        hard.set_pitch_bloom_depth(2.0);

        soft.strike(146.83, 0.25);
        hard.strike(146.83, 0.95);
        assert!(
            hard.current_pitch_bloom_st() > soft.current_pitch_bloom_st() * 5.0,
            "Hard strike should produce much stronger nonlinear pitch bloom: hard={}, soft={}",
            hard.current_pitch_bloom_st(),
            soft.current_pitch_bloom_st()
        );

        // Render 4 seconds and verify finite, bounded output decaying cleanly to near-silence
        hard.set_decay(0.45, 0.55);
        let mut max_peak = 0.0_f32;
        let mut tail_peak = 0.0_f32;
        for i in 0..(fs as usize * 4) {
            let (l, r) = hard.tick();
            assert!(l.is_finite() && r.is_finite());
            let pk = l.abs().max(r.abs());
            max_peak = max_peak.max(pk);
            if i >= fs as usize * 3 {
                tail_peak = tail_peak.max(pk);
            }
        }
        assert!(max_peak > 0.01 && max_peak <= 1.0, "peak out of bounds: {max_peak}");
        assert!(
            tail_peak < max_peak * 0.02,
            "Coupled resonator failed to decay cleanly: tail={tail_peak}, peak={max_peak}"
        );
        assert!(
            hard.current_pitch_bloom_st() < 1e-3,
            "Pitch bloom should settle back to zero"
        );
    }

    #[test]
    fn noise_burst_and_bow_friction_exciters_are_finite_and_bounded() {
        let fs = 48_000.0;
        for (exc, ka, kb) in [
            (ExciterType::NoiseBurst, ResonatorAKind::StiffString, ResonatorBKind::MetalPlate),
            (ExciterType::BowFriction, ResonatorAKind::StiffString, ResonatorBKind::WoodPlate),
        ] {
            let mut r = CoupledResonator::new(fs, exc, ka, kb);
            r.set_coupling(0.5);
            r.strike(329.63, 0.8);
            let mut l = vec![0.0_f32; 4800];
            let mut rr = vec![0.0_f32; 4800];
            r.render(&mut l, &mut rr);
            r.release_bow();
            assert!(l.iter().chain(&rr).all(|s| s.is_finite() && s.abs() <= 1.0));
            let rms = (l.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / l.len() as f64).sqrt();
            assert!(rms > 1e-4, "{exc:?} produced silent output");
        }
    }
}
