//! Non-linear McIntyre-Schumacher-Woodhouse (MSW) stick-slip bow exciter with:
//! - Closed-form hysteretic hyperbolic friction curve with sub-sample slip interpolation
//! - Torsional string admittance (damps high-frequency stick-slip chatter)
//! - Sample-rate-invariant bow-position & bow-pressure Helmholtz corner-rounding LP
//! - Slip-gated band-passed horsehair rosin texture & velocity/acceleration bite

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use crate::rng::DetRng;

const MU_S: f32 = 0.80;
const MU_D: f32 = 0.30;
const TORSION_RHO: f32 = 0.35;
const TORSION_CORNER: f32 = 3.0;
const V0_REL: f32 = 0.30;

#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.99995)
}

#[derive(Debug, Clone, Copy)]
pub struct BowExciter {
    sample_rate: f32,
    rosin_lp: f32,
    rosin_hp_x1: f32,
    rosin_hp_y1: f32,
    hair_compliance_lp: f32,
    sticking: bool,
    slip_sign: f32,
    d_prev: f32,
    tors_x: f32,
    tors_y: f32,
    prev_bow_vel: f32,
    last_friction_force: f32,
    last_string_vel: f32,
}

impl BowExciter {
    pub const fn new() -> Self {
        Self::with_sample_rate(48_000.0)
    }

    pub const fn with_sample_rate(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            rosin_lp: 0.0,
            rosin_hp_x1: 0.0,
            rosin_hp_y1: 0.0,
            hair_compliance_lp: 0.0,
            sticking: true,
            slip_sign: 0.0,
            d_prev: 0.0,
            tors_x: 0.0,
            tors_y: 0.0,
            prev_bow_vel: 0.0,
            last_friction_force: 0.0,
            last_string_vel: 0.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
    }

    pub fn clear(&mut self) {
        self.rosin_lp = 0.0;
        self.rosin_hp_x1 = 0.0;
        self.rosin_hp_y1 = 0.0;
        self.hair_compliance_lp = 0.0;
        self.sticking = true;
        self.slip_sign = 0.0;
        self.d_prev = 0.0;
        self.tors_x = 0.0;
        self.tors_y = 0.0;
        self.prev_bow_vel = 0.0;
        self.last_friction_force = 0.0;
        self.last_string_vel = 0.0;
    }

    /// Closed-form MSW hysteretic stick-slip junction with hyperbolic friction
    /// `mu(u) = mu_d + (mu_s - mu_d) * v0 / (v0 + |u|)`. Returns `f = v - v_h = F / 2Z`.
    #[inline]
    fn solve_junction(&mut self, v_h: f32, v_bow: f32, f_b: f32, v0: f32) -> f32 {
        let d = v_bow - v_h;
        let f_static = MU_S * f_b;
        let d_prev = self.d_prev;
        self.d_prev = d;

        let solve_slip = |d_val: f32| -> Option<f32> {
            let d_eff = d_val.abs();
            let b_term = d_eff - MU_D * f_b - v0;
            let disc = b_term * b_term + 4.0 * (d_eff - f_static) * v0;
            if disc < 0.0 {
                return None;
            }
            let s = 0.5 * (b_term + disc.sqrt());
            if s > 1e-7 {
                Some(if d_val >= 0.0 { d_val - s } else { d_val + s })
            } else {
                None
            }
        };

        if self.sticking {
            if d.abs() <= f_static {
                return d;
            }
            self.sticking = false;
            self.slip_sign = if d >= 0.0 { -1.0 } else { 1.0 };
            // Sub-sample release interpolation prevents period lock to the sample grid
            let denom = (d.abs() - d_prev.abs()).max(1e-9);
            let al = ((f_static - d_prev.abs()) / denom).clamp(0.0, 1.0);
            let f_s = solve_slip(d).unwrap_or(d.signum() * f_static);
            return al * d.signum() * f_static + (1.0 - al) * f_s;
        }

        let d_mag = -self.slip_sign * d;
        if d_mag <= MU_D * f_b * 0.98 {
            if d.abs() <= f_static {
                self.sticking = true;
                return d;
            }
            self.slip_sign = if d >= 0.0 { -1.0 } else { 1.0 };
        }

        match solve_slip(d) {
            Some(f) => f,
            None => {
                self.sticking = true;
                d.clamp(-f_static, f_static)
            }
        }
    }

    /// Physically parameterized bow excitation with bow-position (`beta`) and
    /// pitch (`freq_hz`) coupling for Schelleng-wedge force & Helmholtz corner rounding.
    ///
    /// Returns `(v_delta, rosin_tap)` where `v_delta` is the outgoing velocity wave
    /// injection and `rosin_tap` is the direct horsehair scrape radiated to the bridge.
    #[inline]
    pub fn excite_physical(
        &mut self,
        v_incoming: f32,
        bow_vel: f32,
        bow_pressure: f32,
        beta: f32,
        freq_hz: f32,
        rosin_amount: f32,
        rng: &mut DetRng,
    ) -> (f32, f32) {
        let fs = self.sample_rate.max(8000.0);
        let f0 = freq_hz.clamp(28.0, fs * 0.20);
        let beta_clamped = beta.clamp(0.035, 0.38);

        // Sample-rate-invariant band-passed horsehair rosin noise (~950 Hz - 4.2 kHz)
        let white = rng.next_bipolar();
        let lp_p = lp_pole(4200.0, fs);
        let hp_p = lp_pole(950.0, fs);
        self.rosin_lp = (1.0 - lp_p) * white + lp_p * self.rosin_lp;
        let hp = self.rosin_lp - self.rosin_hp_x1 + hp_p * self.rosin_hp_y1;
        self.rosin_hp_x1 = self.rosin_lp;
        self.rosin_hp_y1 = hp;

        // Sample-rate-invariant bow acceleration (adds transient bite on attacks & bow changes)
        let sr_scale = fs / 48_000.0;
        let bow_accel = ((bow_vel - self.prev_bow_vel).abs() * sr_scale).min(0.25);
        self.prev_bow_vel = bow_vel;

        let bow_speed = bow_vel.abs();
        let pres = bow_pressure.clamp(0.0, 1.0);

        // Clean bow-lift release: hair leaves string without damping or abrupt step
        if bow_speed < 1e-4 && pres < 1e-3 {
            let decay = (-1.0 / (0.004 * fs)).exp();
            self.hair_compliance_lp *= decay;
            self.tors_x *= decay;
            self.tors_y *= decay;
            self.sticking = false;
            self.last_friction_force = self.hair_compliance_lp;
            self.last_string_vel = v_incoming;
            return (0.0, 0.0);
        }

        // Schelleng-wedge normal force F_b ~ kappa / (beta * (mu_s - mu_d)) * v_bow:
        // Pressure rides smoothly from airy flautando (lower edge) to rich core (upper edge).
        let kappa = 0.48 * 3.0_f32.powf(2.0 * pres - 1.0);
        let lead = 0.14 * bow_accel * (0.35 + 0.65 * pres);
        let pres_gate = (pres * 2.4).min(1.0);
        let f_b = (kappa / (beta_clamped * (MU_S - MU_D))) * (bow_speed + lead) * pres_gate;

        // Torsional admittance: below 3*f0 twist is a spring, above it torsional wave is absorbed
        let tors_a = lp_pole((TORSION_CORNER * f0).min(0.20 * fs), fs);
        let m = tors_a * (self.tors_y - self.tors_x);
        let g = 1.0 + TORSION_RHO * tors_a;

        let v0 = V0_REL * bow_speed.max(0.015) + 1e-4;
        let raw_f = if f_b > 1e-6 {
            let f = self.solve_junction(v_incoming + TORSION_RHO * m, bow_vel, g * f_b, v0) / g;
            // Rosin friction is rough only while the hair is slipping across the string
            if self.sticking {
                f
            } else {
                let rough = (hp * rosin_amount * 0.22).clamp(-0.35, 0.35);
                f * (1.0 + rough)
            }
        } else {
            self.sticking = false;
            0.0
        };

        // Physical Helmholtz corner-rounding LP (bow-position & bow-pressure brightness):
        // Sul ponticello (small beta) & higher pressure keep the corner sharp (bright);
        // Sul tasto (large beta) & light pressure round the corner (warm, flute-like).
        let kc = (13.5 * 3.0_f32.powf(pres - 0.5) * (0.11 / beta_clamped).powf(1.15))
            .clamp(2.5, 0.30 * fs / f0);
        let soft_fc = (kc * f0).clamp(380.0, fs * 0.38);
        let soft_p = lp_pole(soft_fc, fs);
        self.hair_compliance_lp = (1.0 - soft_p) * raw_f + soft_p * self.hair_compliance_lp;
        let v_delta = self.hair_compliance_lp;

        self.tors_y = tors_a * v_delta + m;
        self.tors_x = v_delta;

        self.last_friction_force = v_delta;
        self.last_string_vel = v_incoming + v_delta;

        // Realistic horsehair rosin texture radiated into the bridge/body
        let rosin_tap =
            hp * rosin_amount * (bow_speed * (0.012 + 0.020 * pres) + 0.38 * bow_accel);
        (v_delta, rosin_tap)
    }

    /// Compute outgoing velocity impulse `v_delta` and direct rosin scrape tap.
    /// Preserves the legacy 5-argument signature for backwards compatibility.
    #[inline]
    pub fn excite(
        &mut self,
        v_incoming: f32,
        bow_vel: f32,
        bow_pressure: f32,
        rosin_amount: f32,
        rng: &mut DetRng,
    ) -> (f32, f32) {
        self.excite_physical(v_incoming, bow_vel, bow_pressure, 0.12, 440.0, rosin_amount, rng)
    }

    /// Estimated low-frequency phase delay (in samples) of the corner-rounding filter
    /// for accurate pitch compensation.
    #[inline]
    pub fn corner_phase_delay_samples(&self, bow_pressure: f32, beta: f32, freq_hz: f32) -> f32 {
        let fs = self.sample_rate.max(8000.0);
        let f0 = freq_hz.clamp(28.0, fs * 0.20);
        let beta_clamped = beta.clamp(0.035, 0.38);
        let pres = bow_pressure.clamp(0.0, 1.0);
        let kc = (13.5 * 3.0_f32.powf(pres - 0.5) * (0.11 / beta_clamped).powf(1.15))
            .clamp(2.5, 0.30 * fs / f0);
        0.20 * fs * (1.0 / kc.max(1.0)).atan() / (TAU * f0)
    }

    #[inline]
    pub fn last_friction_force(&self) -> f32 {
        self.last_friction_force
    }

    #[inline]
    pub fn last_string_vel(&self) -> f32 {
        self.last_string_vel
    }
}
