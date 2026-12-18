//! Circuit-modeled analog dynamics, diode-clipper pedals, and 12AX7 tube amplifier.
//! Zero external dependencies; zero heap allocations inside `process()`.

use crate::dsp::{
    db_to_lin, fast_tanh, flush_denormal, lin_to_db, Biquad, BiquadKind, DcBlocker, OnePole,
    Oversampler2x, Oversampler4x, Oversampler8x, Smoother,
};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

// ============================================================================
// 1. NoiseGate — Fast Hysteresis Studio Gate
// ============================================================================

const GATE_CONTROLS: [ControlSpec; 6] = [
    ControlSpec::new("threshold", "Threshold", ControlGroup::Dynamics, 0.35, false, "dB"),
    ControlSpec::new("attack", "Attack", ControlGroup::Dynamics, 0.08, false, "ms"),
    ControlSpec::new("release", "Release", ControlGroup::Dynamics, 0.25, false, "ms"),
    ControlSpec::new("hold", "Hold", ControlGroup::Dynamics, 0.15, false, "ms"),
    ControlSpec::new("range", "Range", ControlGroup::Dynamics, 0.0, false, "dB"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateState {
    Closed,
    Open,
    Hold,
}

pub struct NoiseGate {
    sr: f32,
    threshold_norm: f32,
    attack_norm: f32,
    release_norm: f32,
    hold_norm: f32,
    range_norm: f32,
    bypass: bool,

    // Derived DSP parameters
    open_thresh_db: f32,
    close_thresh_db: f32,
    attack_coeff: f32,
    release_coeff: f32,
    hold_samples: u32,
    range_lin: f32,
    det_attack: f32,
    det_release: f32,

    // Runtime state
    env: f32,
    gain: f32,
    hold_counter: u32,
    state: GateState,
}

impl Default for NoiseGate {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl NoiseGate {
    pub fn new(sr: f32) -> Self {
        let mut g = Self {
            sr: sr.max(8000.0),
            threshold_norm: 0.35,
            attack_norm: 0.08,
            release_norm: 0.25,
            hold_norm: 0.15,
            range_norm: 0.0,
            bypass: false,
            open_thresh_db: -52.0,
            close_thresh_db: -56.0,
            attack_coeff: 0.01,
            release_coeff: 0.001,
            hold_samples: 0,
            range_lin: 0.0001,
            det_attack: 0.1,
            det_release: 0.005,
            env: 0.0,
            gain: 0.0001,
            hold_counter: 0,
            state: GateState::Closed,
        };
        g.update_coeffs();
        g.gain = g.range_lin;
        g
    }

    fn update_coeffs(&mut self) {
        let sr = self.sr.max(8000.0);
        // threshold: -80 .. 0 dB
        self.open_thresh_db = -80.0 + self.threshold_norm * 80.0;
        // 4 dB hysteresis band prevents gate chatter around threshold
        self.close_thresh_db = (self.open_thresh_db - 4.0).max(-84.0);

        // attack: 0.1 .. 50 ms (exponential curve)
        let atk_ms = 0.1 * (500.0_f32).powf(self.attack_norm);
        self.attack_coeff = 1.0 - (-1.0 / (atk_ms * 0.001 * sr).max(1.0)).exp();

        // release: 5 .. 500 ms (exponential curve)
        let rel_ms = 5.0 * (100.0_f32).powf(self.release_norm);
        self.release_coeff = 1.0 - (-1.0 / (rel_ms * 0.001 * sr).max(1.0)).exp();

        // hold: 0 .. 300 ms
        let hold_ms = self.hold_norm * self.hold_norm * 300.0;
        self.hold_samples = (hold_ms * 0.001 * sr) as u32;

        // range: -80 .. 0 dB floor
        let range_db = -80.0 + self.range_norm * 80.0;
        self.range_lin = if range_db <= -79.5 {
            0.0
        } else {
            db_to_lin(range_db)
        };

        // Fast sidechain detector (~0.4 ms attack, ~18 ms release)
        self.det_attack = 1.0 - (-1.0 / (0.0004 * sr).max(1.0)).exp();
        self.det_release = 1.0 - (-1.0 / (0.018 * sr).max(1.0)).exp();
    }
}

impl VoltEffect for NoiseGate {
    fn id(&self) -> &'static str {
        "noise_gate"
    }

    fn name(&self) -> &'static str {
        "Studio Noise Gate"
    }

    fn family(&self) -> &'static str {
        "Dynamics"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &GATE_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "threshold" => self.threshold_norm = v,
            "attack" => self.attack_norm = v,
            "release" => self.release_norm = v,
            "hold" => self.hold_norm = v,
            "range" => self.range_norm = v,
            "bypass" => {
                self.bypass = v >= 0.5;
                return true;
            }
            _ => return false,
        }
        self.update_coeffs();
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "threshold" => Some(self.threshold_norm),
            "attack" => Some(self.attack_norm),
            "release" => Some(self.release_norm),
            "hold" => Some(self.hold_norm),
            "range" => Some(self.range_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.update_coeffs();
    }

    fn reset(&mut self) {
        self.env = 0.0;
        self.gain = self.range_lin;
        self.hold_counter = 0;
        self.state = GateState::Closed;
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        for i in 0..n {
            let peak = left[i].abs().max(right[i].abs());
            let det_c = if peak > self.env {
                self.det_attack
            } else {
                self.det_release
            };
            self.env = flush_denormal(self.env + (peak - self.env) * det_c);
            let env_db = lin_to_db(self.env);

            match self.state {
                GateState::Closed => {
                    if env_db >= self.open_thresh_db {
                        self.state = GateState::Open;
                        self.hold_counter = self.hold_samples;
                    }
                }
                GateState::Open => {
                    if env_db < self.close_thresh_db {
                        if self.hold_samples > 0 {
                            self.state = GateState::Hold;
                            self.hold_counter = self.hold_samples;
                        } else {
                            self.state = GateState::Closed;
                        }
                    } else {
                        self.hold_counter = self.hold_samples;
                    }
                }
                GateState::Hold => {
                    if env_db >= self.open_thresh_db {
                        self.state = GateState::Open;
                        self.hold_counter = self.hold_samples;
                    } else if self.hold_counter > 0 {
                        self.hold_counter -= 1;
                    } else {
                        self.state = GateState::Closed;
                    }
                }
            }

            let target = match self.state {
                GateState::Open | GateState::Hold => 1.0,
                GateState::Closed => self.range_lin,
            };
            let coeff = if target > self.gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.gain = flush_denormal(self.gain + (target - self.gain) * coeff);

            left[i] *= self.gain;
            right[i] *= self.gain;
        }
    }
}

// ============================================================================
// 2. PedalDrive — 8x-Oversampled WDF Wright-Omega Diode-Clipper Pedal
// ============================================================================

/// Selectable analog distortion/overdrive topologies in [`PedalDrive`].
/// Modes 0..=3 preserve 100% backwards-compatible `set_control("mode", 0.0..=1.0)` mapping;
/// Modes 4 & 5 (`KlonCentaur`, `BigMuffPi`) are selectable via [`PedalDrive::set_mode`] /
/// [`PedalDrive::set_pedal_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum PedalMode {
    SiliconOd = 0,
    TubeScreamer = 1,
    HardClipRat = 2,
    GermaniumFuzz = 3,
    KlonCentaur = 4,
    BigMuffPi = 5,
    /// Dual-LED shunt clipper + LM308 slew-limiting + passive reverse-log filter (Turbo RAT style).
    TurboRatLed = 6,
}

const PEDAL_CONTROLS: [ControlSpec; 6] = [
    ControlSpec::new("mode", "Topology", ControlGroup::Pedal, 0.0, false, ""),
    ControlSpec::new("drive", "Drive", ControlGroup::Pedal, 0.45, false, ""),
    ControlSpec::new("tone", "Tone", ControlGroup::Pedal, 0.55, false, ""),
    ControlSpec::new("level", "Level", ControlGroup::Pedal, 0.60, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Pedal, 1.0, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[derive(Debug, Clone, Copy)]
struct DiodeParams {
    r_is_pos: f32,
    r_is_neg: f32,
    inv_nvt_pos: f32,
    inv_nvt_neg: f32,
    clean_blend: f32,
    out_makeup: f32,
    /// Series source resistance Rs (Ohms) for the WDF RC-Diode scattering junction.
    r_s: f32,
    /// Parallel smoothing capacitor Cp (Farads) across the antiparallel diode pair.
    c_p: f32,
}

impl DiodeParams {
    fn for_mode(mode: usize) -> Self {
        match mode {
            // 0: Symmetric Silicon OD (1N4148 antiparallel pair, Klon/OD-1 style RC junction)
            0 => Self {
                r_is_pos: 2.5e-5,
                r_is_neg: 2.5e-5,
                inv_nvt_pos: 1.0 / 0.045,
                inv_nvt_neg: 1.0 / 0.045,
                clean_blend: 0.12,
                out_makeup: 1.45,
                r_s: 10_000.0,
                c_p: 2.2e-9,
            },
            // 1: Asymmetric Tube Screamer (2x 1N4148 vs 1x 1N4148 + feedback cap)
            1 => Self {
                r_is_pos: 2.5e-5,
                r_is_neg: 1.2e-5,
                inv_nvt_pos: 1.0 / 0.046,
                inv_nvt_neg: 1.0 / 0.088,
                clean_blend: 0.24,
                out_makeup: 1.35,
                r_s: 10_000.0,
                c_p: 3.3e-9,
            },
            // 2: Hard-Clip Distortion (RAT / DS-1 high-gain shunt silicon clipper + smoothing cap)
            2 => Self {
                r_is_pos: 6.0e-5,
                r_is_neg: 6.0e-5,
                inv_nvt_pos: 1.0 / 0.036,
                inv_nvt_neg: 1.0 / 0.036,
                clean_blend: 0.0,
                out_makeup: 1.95,
                r_s: 4_700.0,
                c_p: 4.7e-9,
            },
            // 3: Germanium Fuzz (low-Vf asymmetric germanium pair + warm junction capacitance)
            3 => Self {
                r_is_pos: 1.2e-3,
                r_is_neg: 3.5e-4,
                inv_nvt_pos: 1.0 / 0.032,
                inv_nvt_neg: 1.0 / 0.052,
                clean_blend: 0.0,
                out_makeup: 2.45,
                r_s: 10_000.0,
                c_p: 4.7e-9,
            },
            // 4: Klon Centaur (18V charge-pump + 1N34A symmetric germanium antiparallel clipper)
            4 => Self {
                r_is_pos: 1.8e-4,
                r_is_neg: 1.8e-4,
                inv_nvt_pos: 1.0 / 0.038,
                inv_nvt_neg: 1.0 / 0.038,
                clean_blend: 0.0,
                out_makeup: 1.65,
                r_s: 10_000.0,
                c_p: 1.8e-9,
            },
            // 5: Big Muff Pi (uses 4-stage cascaded BJT soft-clipping in process())
            5 => Self {
                r_is_pos: 2.5e-5,
                r_is_neg: 2.5e-5,
                inv_nvt_pos: 1.0 / 0.045,
                inv_nvt_neg: 1.0 / 0.045,
                clean_blend: 0.0,
                out_makeup: 1.35,
                r_s: 10_000.0,
                c_p: 2.2e-9,
            },
            // 6: Turbo RAT LED (red LED shunt clipper: higher Vf ~1.7 V, punchy headroom)
            _ => Self {
                r_is_pos: 1.5e-6,
                r_is_neg: 1.5e-6,
                inv_nvt_pos: 1.0 / 0.095,
                inv_nvt_neg: 1.0 / 0.095,
                clean_blend: 0.0,
                out_makeup: 1.25,
                r_s: 4_700.0,
                c_p: 4.7e-9,
            },
        }
    }
}

/// D'Angelo (2019) fast 4th-order piecewise approximation of the Wright Omega function `ω(x)`
/// satisfying `ω(x) + ln(ω(x)) = x` for all real `x`, with one closed-form Fritsch refinement.
/// Zero iteration loops, strictly positive, accurate to `f32` machine precision across `[-25, +∞)`.
#[inline(always)]
fn wright_omega_f32(x: f32) -> f32 {
    // Split at X1 = -2.0 so the D'Angelo (2019) cubic polynomial stays strictly positive
    // (>= 0.106) on [X1, X2) while the analytic exp(x) branch handles (-inf, X1) with
    // exact residual r = -y and zero catastrophic cancellation.
    const X1: f32 = -2.0;
    const X2: f32 = 8.0;
    const A: f32 = -1.314_293_2e-3;
    const B: f32 = 4.775_931_4e-2;
    const C: f32 = 3.631_952_7e-1;
    const D: f32 = 6.313_183_5e-1;

    if x < -25.0 {
        return 0.0;
    }
    if x < X1 {
        // For x < X1, y0 = exp(x) has exact analytic ln(y0) == x, so residual r = -y0
        // with zero catastrophic cancellation and no ln() call.
        let y = x.exp();
        let r = -y;
        let u = 1.0 + y;
        let q = 2.0 * u * (u + (2.0 / 3.0) * r);
        let e = (r / u) * (q - r) / (q - 2.0 * r);
        return y * (1.0 + e);
    }

    let y = if x < X2 {
        D + x * (C + x * (B + x * A))
    } else {
        x - x.ln()
    };

    // Single closed-form Fritsch (4th-order) refinement step
    let r = x - y - y.ln();
    let u = 1.0 + y;
    let q = 2.0 * u * (u + (2.0 / 3.0) * r);
    let e = (r / u) * (q - r) / (q - 2.0 * r);
    y * (1.0 + e)
}

/// Precomputed ChowDSP-style 3-port Parallel WDF Adaptor coefficients for an RC-Diode clipper:
///   Port 1: Resistive Voltage Source (Vs, Rs) -> G1 = 1 / Rs
///   Port 2: Bilinear Capacitor (Cp, state b_c) -> G2 = 2 * os_sr * Cp
///   Port 3: Antiparallel Shockley Diode Pair root -> Rp = 1 / (G1 + G2)
#[derive(Debug, Clone, Copy)]
struct WdfRcDiodeCoeffs {
    gamma_1: f32,
    gamma_2: f32,
    rp_is_pos: f32,
    rp_is_neg: f32,
    nvt_pos: f32,
    nvt_neg: f32,
    log_rp_is_over_nvt_pos: f32,
    log_rp_is_over_nvt_neg: f32,
}

impl WdfRcDiodeCoeffs {
    #[inline]
    fn new(dp: &DiodeParams, os_sr: f32) -> Self {
        let g1 = 1.0 / dp.r_s;
        let g2 = 2.0 * os_sr.max(16000.0) * dp.c_p;
        let gp = g1 + g2;
        let rp = 1.0 / gp;
        let gamma_1 = g1 * rp;
        let gamma_2 = 1.0 - gamma_1;
        // Scale saturation currents by Rp / Rs so DC transfer matches Rs * Is exactly
        let scale = rp / dp.r_s;
        let rp_is_pos = (dp.r_is_pos * scale).max(1e-12);
        let rp_is_neg = (dp.r_is_neg * scale).max(1e-12);
        let nvt_pos = 1.0 / dp.inv_nvt_pos;
        let nvt_neg = 1.0 / dp.inv_nvt_neg;
        Self {
            gamma_1,
            gamma_2,
            rp_is_pos,
            rp_is_neg,
            nvt_pos,
            nvt_neg,
            log_rp_is_over_nvt_pos: (rp_is_pos * dp.inv_nvt_pos).ln(),
            log_rp_is_over_nvt_neg: (rp_is_neg * dp.inv_nvt_neg).ln(),
        }
    }
}

/// Closed-form Wright-Omega WDF RC-Diode scattering junction step (Werner 2015 / D'Angelo 2019):
/// 1. Parallel adaptor computes incident wave `a_d = gamma_1 * v_s + gamma_2 * b_c`.
/// 2. Root antiparallel Shockley diode pair solves `v + Rp*Is*(exp(v/nVt) - 1) = a_d`
///    in exact closed form via `v = a_d + Rp*Is - nVt * ω((a_d + Rp*Is)/nVt + ln(Rp*Is/nVt))`
///    (zero Newton-Raphson iterations, unconditional WDF passivity `|2v - a_d| <= |a_d|`,
///    and logarithmic growth with zero artificial clamping at arbitrarily high drive).
/// 3. Parallel adaptor scatters reflected wave back into capacitor state: `b_c_next = 2*v - b_c`.
#[inline(always)]
fn tick_wdf_rc_diode(
    v_s: f32,
    prev_v: &mut f32,
    b_c: &mut f32,
    p: &DiodeParams,
    wdf: &WdfRcDiodeCoeffs,
) -> f32 {
    // 1. Incident wave arriving at the antiparallel diode root
    let a_d = wdf.gamma_1 * v_s + wdf.gamma_2 * (*b_c);

    // 2. Closed-form Wright-Omega Shockley diode scattering (zero NR iterations, no clamp)
    let v = if a_d >= 0.0 {
        let x = (a_d + wdf.rp_is_pos) * p.inv_nvt_pos + wdf.log_rp_is_over_nvt_pos;
        let w = wright_omega_f32(x);
        let v_raw = if x < 8.0 {
            a_d + wdf.rp_is_pos - wdf.nvt_pos * w
        } else {
            // Cancellation-free exact identity: a + Rp*Is - nVt*ω(x) == nVt*(ln(ω(x)) - ln(Rp*Is/nVt))
            wdf.nvt_pos * (w.ln() - wdf.log_rp_is_over_nvt_pos)
        };
        v_raw.clamp(0.0, a_d)
    } else {
        let a_abs = -a_d;
        let x = (a_abs + wdf.rp_is_neg) * p.inv_nvt_neg + wdf.log_rp_is_over_nvt_neg;
        let w = wright_omega_f32(x);
        let v_abs = if x < 8.0 {
            a_abs + wdf.rp_is_neg - wdf.nvt_neg * w
        } else {
            wdf.nvt_neg * (w.ln() - wdf.log_rp_is_over_nvt_neg)
        };
        -v_abs.clamp(0.0, a_abs)
    };

    let v = flush_denormal(v);
    // 3. Exact parallel WDF adaptor wave reflection into smoothing capacitor Cp
    *b_c = flush_denormal(2.0 * v - *b_c);
    *prev_v = v;
    v
}

/// Feedback-diode clipper of the TS808 gain stage (Yeh 2009, ch. 3): the op-amp drives
/// Rf in parallel with an antiparallel 1N914 pair, so the feedback voltage obeys
///   v + Rf * (Is+ (e^(v/nVt) - 1) - Is- (e^(-v/nVt) - 1)) = u,  u = linear stage output.
/// Seeded with the asinh asymptote, then two Newton steps (exact to < 1e-5 V).
#[inline(always)]
fn ts_feedback_clip(u: f32, rf: f32, prev: f32) -> f32 {
    const IS_P: f32 = 2.52e-9;
    const IS_N: f32 = 2.75e-9; // ~10% pair mismatch -> the faint 2nd harmonic of real units
    const NVT: f32 = 0.04519;
    let kp = rf * IS_P;
    let kn = rf * IS_N;
    let k = 0.5 * (kp + kn);
    let mut v = if (u - prev).abs() < 0.05 { prev } else { NVT * (u / (2.0 * k)).asinh() };
    for _ in 0..3 {
        let ep = (v / NVT).clamp(-30.0, 30.0).exp();
        let en = (-v / NVT).clamp(-30.0, 30.0).exp();
        let f = v + kp * (ep - 1.0) - kn * (en - 1.0) - u;
        let df = 1.0 + (kp * ep + kn * en) / NVT;
        let step = f / df;
        v -= step;
        if step.abs() < 1e-6 {
            break;
        }
    }
    v
}

/// First-order antiderivative-antialiasing (Parker et al. 2016; Bilbao 2017) of the implicit
/// TS feedback clipper v = g(u). With u(v) known in closed form,
///   F(u) = u*v - [v^2/2 + kp*(nVt*e^(v/nVt) - v) + kn*(nVt*e^(-v/nVt) + v)]
/// and the antialiased output is (F(u_n) - F(u_{n-1})) / (u_n - u_{n-1}). Evaluated in f64.
#[inline(always)]
fn ts_clip_antiderivative(u: f32, v: f32, rf: f32) -> f64 {
    const IS_P: f64 = 2.52e-9;
    const IS_N: f64 = 2.75e-9;
    const NVT: f64 = 0.04519;
    let (u, v, rf) = (u as f64, v as f64, rf as f64);
    let (kp, kn) = (rf * IS_P, rf * IS_N);
    let x = (v / NVT).clamp(-40.0, 40.0);
    u * v - (0.5 * v * v + kp * (NVT * x.exp() - v) + kn * (NVT * (-x).exp() + v))
}

/// ln(cosh(x)), overflow-safe: the antiderivative of tanh.
#[inline(always)]
fn ln_cosh(x: f64) -> f64 {
    let a = x.abs();
    a + (-2.0 * a).exp().ln_1p() - core::f64::consts::LN_2
}

/// Op-amp rail saturation `r * tanh(u / r)` with first-order ADAA (state: previous u, F(u)).
#[inline(always)]
fn rail_adaa(u: f32, r: f32, px: &mut f32, pf: &mut f64) -> f32 {
    let xr = (u / r) as f64;
    let f = ln_cosh(xr);
    let dx = xr - (*px / r) as f64;
    let y = if dx.abs() > 1e-5 {
        ((f - *pf) / dx) as f32
    } else {
        fast_tanh(0.5 * (u + *px) / r)
    };
    *px = u;
    *pf = f;
    r * y
}

#[derive(Clone)]
struct PedalChannel {
    in_hp: OnePole,
    pre_mid: Biquad,
    tone: OnePole,
    muff_hp: OnePole,
    out_lp: OnePole,
    dc: DcBlocker,
    os: Oversampler8x,
    // Filters that run inside the oversampled clipping stage
    g_hp1: OnePole,
    g_hp2: OnePole,
    g_lp: OnePole,
    prev_v: f32,
    b_c: f32,
    fuzz_bias_env: f32,
    /// ADAA memory (previous clipper input / its antiderivative) and op-amp slew state
    prev_u: f32,
    prev_f: f64,
    slew: f32,
    rail_x: f32,
    rail_f: f64,
}

impl PedalChannel {
    fn new(sr: f32) -> Self {
        Self {
            in_hp: OnePole::new(),
            pre_mid: Biquad::bypass(),
            tone: OnePole::new(),
            muff_hp: OnePole::new(),
            out_lp: OnePole::new(),
            dc: DcBlocker::new(sr),
            os: Oversampler8x::new(),
            g_hp1: OnePole::new(),
            g_hp2: OnePole::new(),
            g_lp: OnePole::new(),
            prev_v: 0.0,
            b_c: 0.0,
            fuzz_bias_env: 0.0,
            prev_u: 0.0,
            prev_f: 0.0,
            slew: 0.0,
            rail_x: 0.0,
            rail_f: 0.0,
        }
    }

    fn reset(&mut self) {
        self.in_hp.reset();
        self.pre_mid.reset();
        self.tone.reset();
        self.muff_hp.reset();
        self.out_lp.reset();
        self.dc.reset();
        self.os.reset();
        self.g_hp1.reset();
        self.g_hp2.reset();
        self.g_lp.reset();
        self.prev_v = 0.0;
        self.b_c = 0.0;
        self.fuzz_bias_env = 0.0;
        self.prev_u = 0.0;
        self.prev_f = 0.0;
        self.slew = 0.0;
        self.rail_x = 0.0;
        self.rail_f = 0.0;
    }
}

/// Pot tapers: drive pots on these circuits are audio (log) taper.
#[inline(always)]
fn audio_taper(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    // 10% at mid-rotation, like an "A" taper pot
    (x * x * (0.2 + 0.8 * x)).max(0.0)
}

pub struct PedalDrive {
    sr: f32,
    mode_norm: f32,
    mode: usize,
    drive_norm: f32,
    tone_norm: f32,
    level_norm: f32,
    mix_norm: f32,
    bypass: bool,

    drive_sm: Smoother,
    level_sm: Smoother,
    mix_sm: Smoother,
    ch: [PedalChannel; 2],
}

impl Default for PedalDrive {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

/// Per-mode output trims so each circuit sits at the loudness the presets were voiced at.
const PEDAL_OUT_TRIM: [f32; 6] = [0.79, 0.85, 0.86, 1.02, 0.88, 0.84];

impl PedalDrive {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut p = Self {
            sr,
            mode_norm: 0.0,
            mode: 0,
            drive_norm: 0.45,
            tone_norm: 0.55,
            level_norm: 0.60,
            mix_norm: 1.0,
            bypass: false,
            drive_sm: Smoother::new(0.45, 10.0, sr),
            level_sm: Smoother::new(0.60, 10.0, sr),
            mix_sm: Smoother::new(1.0, 10.0, sr),
            ch: [PedalChannel::new(sr), PedalChannel::new(sr)],
        };
        p.update_filters();
        p
    }

    /// Select pedal mode directly (`0..=6`, including Mode 4 Klon, Mode 5 Big Muff Pi, Mode 6 Turbo RAT LED).
    pub fn set_mode(&mut self, mode: usize) {
        self.mode = mode.min(6);
        self.mode_norm = (self.mode as f32 / 3.0).clamp(0.0, 1.0);
        self.update_filters();
    }

    /// Select pedal mode via [`PedalMode`] enum.
    pub fn set_pedal_mode(&mut self, mode: PedalMode) {
        self.set_mode(mode as usize);
    }

    /// Currently active pedal mode index (`0..=5`).
    #[inline]
    pub fn mode(&self) -> usize {
        self.mode
    }

    fn update_filters(&mut self) {
        let sr = self.sr.max(8000.0);
        let t = self.tone_norm.clamp(0.0, 1.0);
        // Input coupling, voicing peak (Biquad), tone (first-order, like the RC networks)
        let (hp_f, mid_f, mid_q, mid_db, tone_fc, out_fc) = match self.mode {
            // Silicon OD (OD-1/SD-1 family): 6 dB/oct tone, 700 Hz .. 14 kHz
            0 => (110.0, 820.0, 0.8, 2.0, 700.0 * (20.0_f32).powf(t), 12_000.0),
            // TS808: input buffer coupling only; the mid hump comes from the gain stage itself.
            // Tone stage: fixed 723 Hz pole (1k / 0.22 uF) with the treble pot setting how much
            // of the top end is blended back (a shelf, applied in process()); output ~7 kHz.
            1 => (25.0, 720.0, 0.7, 0.0, 723.0, 7_000.0),
            // RAT / Turbo RAT "Filter": 1.5k + 100k audio pot with 3.3 nF -> 475 Hz .. 32 kHz, reversed knob
            2 | 6 => {
                let r = 1500.0 + 100_000.0 * audio_taper(1.0 - t);
                let fc = 1.0 / (2.0 * core::f32::consts::PI * r * 3.3e-9);
                (20.0, 1000.0, 0.7, 0.0, fc, 16_000.0)
            }
            // Germanium fuzz: big input cap, warm mids, 6 dB/oct tone
            3 => (55.0, 420.0, 0.7, 3.0, 600.0 * (20.0_f32).powf(t), 9_000.0),
            // 4: Klon Centaur: transparent buffer + 2.0 kHz active shelving treble
            4 => (22.0, 1000.0, 0.7, 0.0, 2000.0, 14_000.0),
            // 5: Big Muff Pi: passive 408 Hz LPF + 1855 Hz HPF crossfade (iconic ~1 kHz mid-scoop!)
            _ => (30.0, 1000.0, 0.7, 0.0, 408.0, 10_000.0),
        };
        for c in &mut self.ch {
            c.in_hp.set(hp_f, sr);
            c.pre_mid.set_params(BiquadKind::Peak, mid_f, mid_q, mid_db, sr);
            c.tone.set(tone_fc, sr);
            c.muff_hp.set(1855.0, sr);
            c.out_lp.set(out_fc, sr);
        }
    }

    /// Drive-dependent filters inside the 8x stage (op-amp GBW, feedback caps, RAT gain legs).
    fn update_gain_filters(&mut self, drv: f32) {
        let osr = self.sr * 8.0;
        let dt = audio_taper(drv);
        match self.mode {
            0 => {
                // TL072-class GBW (~1 MHz) limits the closed-loop bandwidth at high gain
                let a = 1.5 + 140.0 * dt;
                for c in &mut self.ch {
                    c.g_lp.set((1.0e6 / a).clamp(4_000.0, 40_000.0), osr);
                }
            }
            1 => {
                // 4.7k + 0.047 uF leg -> 720 Hz high-pass; 51 pF across Rf -> drive-dependent LPF
                let rf = 51_000.0 + 500_000.0 * dt;
                for c in &mut self.ch {
                    c.g_hp1.set(720.0, osr);
                    c.g_lp.set(1.0 / (2.0 * core::f32::consts::PI * rf * 51e-12), osr);
                }
            }
            2 | 6 => {
                // RAT / Turbo RAT: 47R+2.2uF (1.54 kHz) and 560R+4.7uF (60 Hz) legs; LM308 GBW ~0.7 MHz
                let rd = 100_000.0 * dt;
                let a_mid = 1.0 + rd / 560.0 + 0.5 * rd / 47.0;
                for c in &mut self.ch {
                    c.g_hp1.set(1539.0, osr);
                    c.g_hp2.set(60.5, osr);
                    c.g_lp.set((0.7e6 / a_mid).clamp(350.0, 40_000.0), osr);
                }
            }
            3 => {
                // Transistor Miller capacitance rolls the fuzz top end before the clip
                for c in &mut self.ch {
                    c.g_lp.set(7_500.0, osr);
                }
            }
            4 => {
                // Klon Centaur: ~390 Hz HPF into dirty gain leg, TL072 18V GBW roll-off
                let a = 1.5 + 48.0 * dt;
                for c in &mut self.ch {
                    c.g_hp1.set(390.0, osr);
                    c.g_lp.set((1.0e6 / a).clamp(5_500.0, 40_000.0), osr);
                }
            }
            _ => {
                // Big Muff Pi: interstage coupling HPF (~110 Hz) + dual Miller LPFs
                // across Q2 & Q3 (~6.5 kHz: preserves 4.5 kHz treble shimmer while keeping 5 kHz aliasing < -70 dBc)
                for c in &mut self.ch {
                    c.g_hp1.set(110.0, osr);
                    c.g_lp.set(6_500.0, osr);
                    c.g_hp2.set(6_500.0, osr);
                }
            }
        }
    }
}

impl VoltEffect for PedalDrive {
    fn id(&self) -> &'static str {
        "pedal_drive"
    }

    fn name(&self) -> &'static str {
        "Analog Diode Drive"
    }

    fn family(&self) -> &'static str {
        "Pedal"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &PEDAL_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "mode" => {
                self.mode_norm = v;
                self.mode = (v * 3.0).round() as usize;
                self.update_filters();
            }
            "drive" => {
                self.drive_norm = v;
                self.drive_sm.set_target(v);
            }
            "tone" => {
                self.tone_norm = v;
                self.update_filters();
            }
            "level" => {
                self.level_norm = v;
                self.level_sm.set_target(v);
            }
            "mix" => {
                self.mix_norm = v;
                self.mix_sm.set_target(v);
            }
            "bypass" => {
                self.bypass = v >= 0.5;
            }
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "mode" => Some(self.mode_norm),
            "drive" => Some(self.drive_norm),
            "tone" => Some(self.tone_norm),
            "level" => Some(self.level_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.drive_sm.set_time(10.0, self.sr);
        self.level_sm.set_time(10.0, self.sr);
        self.mix_sm.set_time(10.0, self.sr);
        for c in &mut self.ch {
            c.dc.set_sample_rate(self.sr);
        }
        self.update_filters();
    }

    fn reset(&mut self) {
        self.drive_sm.snap(self.drive_norm);
        self.level_sm.snap(self.level_norm);
        self.mix_sm.snap(self.mix_norm);
        for c in &mut self.ch {
            c.reset();
        }
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let mode = self.mode;
        let mut dp = DiodeParams::for_mode(mode);
        if mode == 2 {
            // RAT: 1N914 pair to ground behind a 1k resistor, no big smoothing cap
            // The Filter network (1.5k + pot, 3.3 nF) hangs on the same node as the diodes,
            // so its cap loads the clipper; seen through the pot it shrinks as Filter turns up.
            dp.r_s = 1_000.0;
            let r_pot = 100_000.0 * audio_taper(1.0 - self.tone_norm);
            dp.c_p = 3.3e-9 * 1_500.0 / (1_500.0 + r_pot) + 0.47e-9;
        }
        let wdf = WdfRcDiodeCoeffs::new(&dp, self.sr * 8.0);
        let bias_coeff = 1.0 - (-1.0 / (0.015 * self.sr * 8.0).max(1.0)).exp();
        let d_now = self.drive_sm.next();
        self.update_gain_filters(d_now);
        let trim = PEDAL_OUT_TRIM[mode.min(5)];
        let slew_step = 0.3e6 / (self.sr * 8.0);
        // TS treble blend above 723 Hz: -21 dB (dark) .. 0 dB (flat, the real pot's maximum)
        let ts_treble = 10.0_f32.powf((-21.0 + 21.0 * self.tone_norm) / 20.0);
        // Klon active treble shelf above 2.0 kHz: -12 dB .. +12 dB (0 dB flat at 0.5)
        let klon_treble = db_to_lin((self.tone_norm - 0.5) * 24.0);
        // LM308 as a GBW-limited integrator whose drive current saturates at the slew rate:
        // small signals see a one-pole at GBW / A, big ones are rate-limited, and the move
        // between the two is smooth (no corners for the oversampler to alias).
        let rat_g = {
            let rd = 100_000.0 * audio_taper(d_now);
            let a_mid = 1.0 + rd / 560.0 + 0.5 * rd / 47.0;
            let fc = (0.7e6 / a_mid).clamp(350.0, 40_000.0);
            1.0 - (-2.0 * core::f32::consts::PI * fc / (self.sr * 8.0)).exp()
        };

        for i in 0..n {
            let drv = self.drive_sm.next();
            let lvl = self.level_sm.next() * 1.8 * trim;
            let mix = self.mix_sm.next();
            let dt = audio_taper(drv);

            let dry_l = left[i];
            let dry_r = right[i];

            for (idx, sample) in [dry_l, dry_r].iter().enumerate() {
                let c = &mut self.ch[idx];
                let x_in = c.pre_mid.tick(c.in_hp.hp(*sample));
                let mut prev_v = c.prev_v;
                let mut b_c = c.b_c;
                let mut bias_env = c.fuzz_bias_env;
                let mut prev_u = c.prev_u;
                let mut prev_f = c.prev_f;
                let mut slew = c.slew;
                let (mut rail_x, mut rail_f) = (c.rail_x, c.rail_f);
                let (g_hp1, g_hp2, g_lp) = (&mut c.g_hp1, &mut c.g_hp2, &mut c.g_lp);

                let clipped = c.os.process_sample(x_in, |x| match mode {
                    0 => {
                        // Op-amp gain -> GBW roll-off -> 1N4148 pair to ground (WDF RC-diode)
                        // 9 V supply: the op-amp output rails at about +/-4.5 V before the diodes
                        let u = g_lp.lp(x * (1.5 + 140.0 * dt));
                        let u = rail_adaa(u, 4.5, &mut rail_x, &mut rail_f);
                        let v = tick_wdf_rc_diode(u, &mut prev_v, &mut b_c, &dp, &wdf);
                        (v + dp.clean_blend * x) * dp.out_makeup
                    }
                    1 => {
                        // TS808: out = in + v_feedback (non-inverting stage, diodes in Rf)
                        let rf = 51_000.0 + 500_000.0 * dt;
                        let u = g_lp.lp(g_hp1.hp(x) * (rf / 4_700.0));
                        let v = ts_feedback_clip(u, rf, prev_v);
                        prev_v = v;
                        let f = ts_clip_antiderivative(u, v, rf);
                        let du = u - prev_u;
                        let v_aa = if du.abs() > 1e-4 {
                            ((f - prev_f) / du as f64) as f32
                        } else {
                            ts_feedback_clip(0.5 * (u + prev_u), rf, v)
                        };
                        prev_u = u;
                        prev_f = f;
                        (x + v_aa) * 1.6
                    }
                    2 | 6 => {
                        // RAT / Turbo RAT: frequency-dependent gain legs, GBW-limited op-amp, rail clip,
                        // then hard 1N914 (mode 2) or red LED (mode 6) clipping to ground
                        let rd = 100_000.0 * dt;
                        let i_leg = g_hp1.hp(x) / 47.0 + g_hp2.hp(x) / 560.0;
                        let u = x + rd * i_leg;
                        let e = rat_g * (u - slew);
                        slew += slew_step * fast_tanh(e / slew_step);
                        let rail = rail_adaa(slew, 4.2, &mut rail_x, &mut rail_f);
                        let v = tick_wdf_rc_diode(rail, &mut prev_v, &mut b_c, &dp, &wdf);
                        v * dp.out_makeup
                    }
                    3 => {
                        // Germanium fuzz with dynamic collector bias shift
                        bias_env = flush_denormal(bias_env + (x.abs() - bias_env) * bias_coeff);
                        let u = g_lp.lp(x * (3.5 + 65.0 * drv * drv) - bias_env * 0.65 * (3.5 + 20.0 * drv));
                        // two-transistor stage swings only a couple of volts
                        let u = rail_adaa(u, 2.2, &mut rail_x, &mut rail_f);
                        let v = tick_wdf_rc_diode(u, &mut prev_v, &mut b_c, &dp, &wdf);
                        v * dp.out_makeup
                    }
                    4 => {
                        // Mode 4: Klon Centaur — 18V charge-pump (+/-9V rail) + dual-ganged gain pot
                        // blending clean buffer down as Wright-Omega 1N34A germanium clipper drives up
                        let clean_g = 1.0 - 0.68 * drv;
                        let dirt_g = 0.10 + 1.55 * drv;
                        let u = g_lp.lp(g_hp1.hp(x) * (1.5 + 48.0 * dt));
                        let u = rail_adaa(u, 9.0, &mut rail_x, &mut rail_f);
                        let v = tick_wdf_rc_diode(u, &mut prev_v, &mut b_c, &dp, &wdf);
                        (clean_g * x + dirt_g * v) * dp.out_makeup
                    }
                    _ => {
                        // Mode 5: Big Muff Pi — 4-stage cascaded BJT soft-clipping with dual
                        // 470 pF Miller caps (Q2 & Q3) inside 8x oversampling
                        let s1 = fast_tanh(x * (2.2 + 5.5 * dt) * 0.5) * 2.0;
                        let s2 = fast_tanh(g_lp.lp(s1) * (1.8 + 5.5 * dt)) * 0.85;
                        let s3 = fast_tanh(g_hp2.lp(g_hp1.hp(s2)) * (2.0 + 6.0 * dt)) * 0.82;
                        let s4 = rail_adaa(s3 * 1.4, 2.8, &mut rail_x, &mut rail_f);
                        s4 * dp.out_makeup
                    }
                });
                c.prev_v = prev_v;
                c.b_c = b_c;
                c.fuzz_bias_env = bias_env;
                c.prev_u = prev_u;
                c.prev_f = prev_f;
                c.slew = slew;
                c.rail_x = rail_x;
                c.rail_f = rail_f;

                let d = c.dc.tick(clipped);
                let toned = match mode {
                    1 => {
                        let lp = c.tone.lp(d);
                        lp + ts_treble * (d - lp)
                    }
                    4 => {
                        // Klon active shelving treble around 2 kHz
                        let lp = c.tone.lp(d);
                        lp + klon_treble * (d - lp)
                    }
                    5 => {
                        // Big Muff Pi passive 408 Hz LPF + 1855 Hz HPF tilt crossfade (1 kHz scoop!)
                        let lp = c.tone.lp(d);
                        let hp = c.muff_hp.hp(d);
                        (lp * (1.0 - self.tone_norm) + hp * self.tone_norm) * 2.2
                    }
                    _ => c.tone.lp(d),
                };
                let wet = c.out_lp.lp(toned) * lvl;
                let out = *sample * (1.0 - mix) + wet * mix;
                if idx == 0 {
                    left[i] = out;
                } else {
                    right[i] = out;
                }
            }
        }
    }
}

// ============================================================================
// 3. TubeAmp — Multi-Stage 12AX7 Triode Preamp + Sag + Tone Stack + OT Sat
// ============================================================================

const AMP_CONTROLS: [ControlSpec; 9] = [
    ControlSpec::new("voicing", "Voicing", ControlGroup::Amp, 0.25, false, ""),
    ControlSpec::new("gain", "Gain", ControlGroup::Amp, 0.45, false, ""),
    ControlSpec::new("bass", "Bass", ControlGroup::Eq, 0.50, false, ""),
    ControlSpec::new("mid", "Mid", ControlGroup::Eq, 0.50, false, ""),
    ControlSpec::new("treble", "Treble", ControlGroup::Eq, 0.50, false, ""),
    ControlSpec::new("presence", "Presence", ControlGroup::Amp, 0.50, false, ""),
    ControlSpec::new("sag", "Power Sag", ControlGroup::Amp, 0.35, false, ""),
    ControlSpec::new("master", "Master", ControlGroup::Amp, 0.55, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[derive(Debug, Clone, Copy)]
struct VoicingProfile {
    stages: usize,
    stage_gains: [f32; 4],
    stage_bias: [f32; 4],
    interstage_hp: f32,
    miller_lp: f32,
    bass_freq: f32,
    mid_freq: f32,
    treble_freq: f32,
    mid_scoop_db: f32,
    ot_drive: f32,
    out_trim: f32,
}

impl VoicingProfile {
    fn for_voicing(v: usize) -> Self {
        match v {
            // 0: Clean Twin / Deluxe (sparkling American clean)
            0 => Self {
                stages: 2,
                stage_gains: [1.5, 1.35, 1.0, 1.0],
                stage_bias: [0.05, 0.07, 0.0, 0.0],
                interstage_hp: 42.0,
                miller_lp: 10500.0,
                bass_freq: 95.0,
                mid_freq: 500.0,
                treble_freq: 3600.0,
                mid_scoop_db: -3.8,
                ot_drive: 0.72,
                out_trim: 0.96,
            },
            // 1: Boutique Clean / Tweed Deluxe (warm edge-of-breakup)
            1 => Self {
                stages: 2,
                stage_gains: [2.5, 2.3, 1.0, 1.0],
                stage_bias: [0.12, 0.16, 0.0, 0.0],
                interstage_hp: 65.0,
                miller_lp: 7000.0,
                bass_freq: 115.0,
                mid_freq: 620.0,
                treble_freq: 2800.0,
                mid_scoop_db: 1.0,
                ot_drive: 1.25,
                out_trim: 0.86,
            },
            // 2: British Crunch / DC30 (chimey EL84/EL34 crunch)
            2 => Self {
                stages: 3,
                stage_gains: [2.35, 2.45, 1.85, 1.0],
                stage_bias: [0.10, 0.14, 0.17, 0.0],
                interstage_hp: 105.0,
                miller_lp: 6800.0,
                bass_freq: 110.0,
                mid_freq: 820.0,
                treble_freq: 3300.0,
                mid_scoop_db: 1.6,
                ot_drive: 1.38,
                out_trim: 0.78,
            },
            // 3: Classic Lead / Plexi (singing 70s/80s Marshall lead)
            3 => Self {
                stages: 3,
                stage_gains: [3.2, 3.0, 2.5, 1.0],
                stage_bias: [0.12, 0.18, 0.20, 0.0],
                interstage_hp: 135.0,
                miller_lp: 5800.0,
                bass_freq: 105.0,
                mid_freq: 860.0,
                treble_freq: 3250.0,
                mid_scoop_db: 2.2,
                ot_drive: 1.55,
                out_trim: 0.72,
            },
            // 4: Modern Hi-Gain / Brown (tight high-gain scooped metal)
            4 => Self {
                stages: 4,
                stage_gains: [3.4, 3.2, 2.8, 2.2],
                stage_bias: [0.10, 0.18, 0.16, 0.22],
                interstage_hp: 165.0,
                miller_lp: 5300.0,
                bass_freq: 90.0,
                mid_freq: 700.0,
                treble_freq: 3500.0,
                mid_scoop_db: -2.0,
                ot_drive: 1.25,
                out_trim: 0.68,
            },
            // 5: Special Extreme / Stealth (saturated modern djent/metal)
            5 => Self {
                stages: 4,
                stage_gains: [3.9, 3.7, 3.2, 2.6],
                stage_bias: [0.12, 0.20, 0.18, 0.24],
                interstage_hp: 210.0,
                miller_lp: 4900.0,
                bass_freq: 82.0,
                mid_freq: 1150.0,
                treble_freq: 3800.0,
                mid_scoop_db: -1.0,
                ot_drive: 1.35,
                out_trim: 0.64,
            },
            // 6: Bass Amp / Eden-Mesa (tight low-end harmonic punch)
            6 => Self {
                stages: 2,
                stage_gains: [1.9, 1.75, 1.0, 1.0],
                stage_bias: [0.08, 0.12, 0.0, 0.0],
                interstage_hp: 28.0,
                miller_lp: 7500.0,
                bass_freq: 65.0,
                mid_freq: 420.0,
                treble_freq: 2600.0,
                mid_scoop_db: 1.2,
                ot_drive: 1.05,
                out_trim: 0.90,
            },
            // 7: Acoustic / Flat Studio Preamp (clean transparent warmth with subtle sheen)
            _ => Self {
                stages: 1,
                stage_gains: [1.15, 1.0, 1.0, 1.0],
                stage_bias: [0.03, 0.0, 0.0, 0.0],
                interstage_hp: 24.0,
                miller_lp: 16500.0,
                bass_freq: 85.0,
                mid_freq: 800.0,
                treble_freq: 4800.0,
                mid_scoop_db: 0.0,
                ot_drive: 0.45,
                out_trim: 1.15,
            },
        }
    }
}

/// C1-continuous (in fact C2-continuous at v = 0) asymmetric 12AX7 transfer:
/// softer positive grid clipping (`POS_GAIN = 1.15`) vs sharper negative cutoff
/// (`NEG_GAIN = 0.85`), with exact unity slope `1.0` from both sides at `v = 0`.
#[inline(always)]
fn triode_transfer(v: f32) -> f32 {
    const POS_GAIN: f32 = 1.15;
    const NEG_GAIN: f32 = 0.85;
    if v >= 0.0 {
        POS_GAIN * fast_tanh(v / POS_GAIN)
    } else {
        NEG_GAIN * fast_tanh(v / NEG_GAIN)
    }
}

#[derive(Clone)]
struct TriodeStage {
    cathode_env: f32,
    hp: Biquad,
    lp: Biquad,
}

impl TriodeStage {
    fn new() -> Self {
        Self {
            cathode_env: 0.0,
            hp: Biquad::bypass(),
            lp: Biquad::bypass(),
        }
    }

    fn reset(&mut self) {
        self.cathode_env = 0.0;
        self.hp.reset();
        self.lp.reset();
    }

    #[inline(always)]
    fn tick(
        &mut self,
        x: f32,
        gain: f32,
        base_bias: f32,
        b_plus: f32,
        env_atk: f32,
        env_rel: f32,
    ) -> f32 {
        let driven = x * gain;
        // Grid conduction creates dynamic cathode bias shift (blocking distortion / bloom)
        let grid_cur = (driven - 0.35).max(0.0);
        let c = if grid_cur > self.cathode_env {
            env_atk
        } else {
            env_rel
        };
        self.cathode_env = flush_denormal(self.cathode_env + (grid_cur - self.cathode_env) * c);

        let bias = base_bias + self.cathode_env * 0.22;
        let headroom = b_plus.max(0.45);
        let v = (driven - bias) / headroom;

        // C1-continuous asymmetric 12AX7 transfer with exact quiescent DC cancellation
        let shaped = triode_transfer(v);
        let dc_offset = triode_transfer(-base_bias / headroom);
        let plate = (shaped - dc_offset) * headroom;
        self.lp.tick(self.hp.tick(plate))
    }
}

/// Physical push-pull output-transformer magnetic core hysteresis & LF compression step.
/// Replaces the backwards additive LF flux boost with:
/// - Push-pull power-tube B+ saturation `v_tube = b_plus * tanh(s / b_plus)`
/// - Leaky magnetic flux integration (`flux`) + domain-wall pinning lag (`mag`)
/// - Incremental core permeability drop `mu = 1 - 0.28 * tanh(b_eff)^2` (authentic LF compression)
/// - Smooth $C^\infty$ hysteresis lag & subtle even-order iron-core remanence asymmetry.
#[inline(always)]
fn tick_ot_hysteresis(
    s: f32,
    b_plus: f32,
    flux: &mut f32,
    mag: &mut f32,
    flux_c: f32,
    lag_c: f32,
) -> f32 {
    let v_tube = fast_tanh(s / b_plus) * b_plus;
    *flux = flush_denormal(*flux + (v_tube - *flux) * flux_c);
    *mag = flush_denormal(*mag + (*flux - *mag) * lag_c);
    let hyst_lag = *flux - *mag;
    let b_eff = *flux * 0.90 + 0.35 * hyst_lag;
    let th = fast_tanh(b_eff);
    let sat_sq = th * th;
    // Incremental core permeability drops smoothly under heavy LF flux (LF compression, never boost)
    let mu = 1.0 - 0.28 * sat_sq;
    v_tube * mu - 0.06 * hyst_lag * sat_sq + 0.025 * (v_tube * v_tube + (*flux) * (*mag))
}

/// Reactive speaker cabinet impedance interaction stage.
/// Models the classic 2nd-order cabinet bass resonance peak (~95 Hz) and
/// voice-coil inductance HF lift (> 1.8 kHz) driven by a finite-damping tube output stage.
#[derive(Clone)]
pub struct SpeakerImpedance {
    bass_res: Biquad,
    vc_induct: Biquad,
    depth: f32,
}

impl SpeakerImpedance {
    pub fn new(sr: f32, depth: f32) -> Self {
        let mut s = Self {
            bass_res: Biquad::bypass(),
            vc_induct: Biquad::bypass(),
            depth: 0.0,
        };
        s.set_params(sr, depth);
        s
    }

    pub fn set_params(&mut self, sr: f32, depth: f32) {
        let sr = sr.max(8000.0);
        let d = depth.clamp(0.0, 1.0);
        self.depth = d;
        if d <= 1e-6 {
            self.bass_res = Biquad::bypass();
            self.vc_induct = Biquad::bypass();
        } else {
            self.bass_res
                .set_params(BiquadKind::Peak, 95.0, 2.6, d * 5.5, sr);
            self.vc_induct
                .set_params(BiquadKind::HighShelf, 1800.0, 0.65, d * 4.5, sr);
        }
    }

    pub fn reset(&mut self) {
        self.bass_res.reset();
        self.vc_induct.reset();
    }

    #[inline(always)]
    pub fn tick(&mut self, x: f32) -> f32 {
        if self.depth <= 1e-6 {
            return x;
        }
        self.vc_induct.tick(self.bass_res.tick(x))
    }
}

#[derive(Clone)]
struct AmpChannel {
    stages: [TriodeStage; 4],
    ts_bass: Biquad,
    ts_mid: Biquad,
    ts_treble: Biquad,
    presence: Biquad,
    /// 4x oversampling around the whole cascaded 12AX7 preamp (the main aliasing source
    /// on high-gain voicings, which made them sound fizzy / "digital").
    pre_os: Oversampler4x,
    ot_os: Oversampler2x,
    ot_dc: DcBlocker,
    spk_imp: SpeakerImpedance,
    ot_flux: f32,
    ot_mag: f32,
}

impl AmpChannel {
    fn new(sr: f32) -> Self {
        Self {
            stages: [
                TriodeStage::new(),
                TriodeStage::new(),
                TriodeStage::new(),
                TriodeStage::new(),
            ],
            ts_bass: Biquad::bypass(),
            ts_mid: Biquad::bypass(),
            ts_treble: Biquad::bypass(),
            presence: Biquad::bypass(),
            pre_os: Oversampler4x::new(),
            ot_os: Oversampler2x::new(),
            ot_dc: DcBlocker::new(sr),
            spk_imp: SpeakerImpedance::new(sr, 0.35),
            ot_flux: 0.0,
            ot_mag: 0.0,
        }
    }

    fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
        self.ts_bass.reset();
        self.ts_mid.reset();
        self.ts_treble.reset();
        self.presence.reset();
        self.ot_os.reset();
        self.pre_os.reset();
        self.ot_dc.reset();
        self.spk_imp.reset();
        self.ot_flux = 0.0;
        self.ot_mag = 0.0;
    }
}

pub struct TubeAmp {
    sr: f32,
    voicing_norm: f32,
    voicing: usize,
    gain_norm: f32,
    bass_norm: f32,
    mid_norm: f32,
    treble_norm: f32,
    presence_norm: f32,
    sag_norm: f32,
    master_norm: f32,
    speaker_impedance_depth: f32,
    bypass: bool,

    gain_sm: Smoother,
    master_sm: Smoother,
    sag_sm: Smoother,
    sag_env: f32,
    ch: [AmpChannel; 2],
}

impl Default for TubeAmp {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl TubeAmp {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut amp = Self {
            sr,
            voicing_norm: 0.25,
            voicing: 2,
            gain_norm: 0.45,
            bass_norm: 0.50,
            mid_norm: 0.50,
            treble_norm: 0.50,
            presence_norm: 0.50,
            sag_norm: 0.35,
            master_norm: 0.55,
            speaker_impedance_depth: 0.35,
            bypass: false,
            gain_sm: Smoother::new(0.45, 12.0, sr),
            master_sm: Smoother::new(0.55, 12.0, sr),
            sag_sm: Smoother::new(0.35, 20.0, sr),
            sag_env: 0.0,
            ch: [AmpChannel::new(sr), AmpChannel::new(sr)],
        };
        amp.update_filters();
        amp
    }

    /// Set reactive speaker cabinet impedance interaction depth (`0.0..=1.0`, default `0.35`).
    pub fn set_speaker_impedance_depth(&mut self, depth: f32) {
        self.speaker_impedance_depth = depth.clamp(0.0, 1.0);
        self.update_filters();
    }

    /// Current reactive speaker cabinet impedance depth (`0.0..=1.0`).
    #[inline]
    pub fn speaker_impedance_depth(&self) -> f32 {
        self.speaker_impedance_depth
    }

    fn update_filters(&mut self) {
        let sr = self.sr.max(8000.0);
        let prof = VoicingProfile::for_voicing(self.voicing);

        // Passive 3-band tone stack gains
        // Passive TMB stacks swing roughly +/-10 dB (bass, treble) and up to -15 dB of mid
        // scoop; presence (power-amp NFB shelf) about +/-8 dB. Centre (0.5) stays flat so
        // existing presets keep their voice; the extremes now sound like real amp knobs.
        let bass_db = (self.bass_norm - 0.5) * 20.0;
        let mid_c = self.mid_norm - 0.5;
        let mid_db = if mid_c < 0.0 { mid_c * 26.0 } else { mid_c * 16.0 } + prof.mid_scoop_db;
        let treble_db = (self.treble_norm - 0.5) * 20.0;
        let pres_db = (self.presence_norm - 0.5) * 16.0;

        for c in &mut self.ch {
            for (idx, st) in c.stages.iter_mut().enumerate() {
                let hp = prof.interstage_hp * (1.0 + 0.18 * idx as f32);
                let lp = prof.miller_lp * (1.0 - 0.06 * idx as f32);
                // Preamp stages run inside the 4x oversampler
                st.hp.set_params(BiquadKind::HighPass, hp, 0.707, 0.0, sr * 4.0);
                st.lp.set_params(BiquadKind::LowPass, lp, 0.707, 0.0, sr * 4.0);
            }
            // Shelf corners sit where a guitar actually has energy (bass ~2x the old corner,
            // treble ~0.6x), like the broad curves of a Fender/Marshall stack.
            c.ts_bass
                .set_params(BiquadKind::LowShelf, prof.bass_freq * 2.1, 0.6, bass_db, sr);
            c.ts_mid
                .set_params(BiquadKind::Peak, prof.mid_freq, 0.7, mid_db, sr);
            c.ts_treble
                .set_params(BiquadKind::HighShelf, prof.treble_freq * 0.6, 0.6, treble_db, sr);
            c.presence
                .set_params(BiquadKind::HighShelf, 2600.0, 0.7, pres_db, sr);
            c.spk_imp.set_params(sr, self.speaker_impedance_depth);
        }
    }
}

impl VoltEffect for TubeAmp {
    fn id(&self) -> &'static str {
        "tube_amp"
    }

    fn name(&self) -> &'static str {
        "12AX7 Tube Amplifier"
    }

    fn family(&self) -> &'static str {
        "Amp"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &AMP_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "voicing" => {
                self.voicing_norm = v;
                self.voicing = (v * 7.0).round() as usize;
                self.update_filters();
            }
            "gain" => {
                self.gain_norm = v;
                self.gain_sm.set_target(v);
            }
            "bass" => {
                self.bass_norm = v;
                self.update_filters();
            }
            "mid" => {
                self.mid_norm = v;
                self.update_filters();
            }
            "treble" => {
                self.treble_norm = v;
                self.update_filters();
            }
            "presence" => {
                self.presence_norm = v;
                self.update_filters();
            }
            "sag" => {
                self.sag_norm = v;
                self.sag_sm.set_target(v);
            }
            "master" => {
                self.master_norm = v;
                self.master_sm.set_target(v);
            }
            "bypass" => {
                self.bypass = v >= 0.5;
            }
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "voicing" => Some(self.voicing_norm),
            "gain" => Some(self.gain_norm),
            "bass" => Some(self.bass_norm),
            "mid" => Some(self.mid_norm),
            "treble" => Some(self.treble_norm),
            "presence" => Some(self.presence_norm),
            "sag" => Some(self.sag_norm),
            "master" => Some(self.master_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.gain_sm.set_time(12.0, self.sr);
        self.master_sm.set_time(12.0, self.sr);
        self.sag_sm.set_time(20.0, self.sr);
        for c in &mut self.ch {
            c.ot_dc.set_sample_rate(self.sr);
        }
        self.update_filters();
    }

    fn reset(&mut self) {
        self.gain_sm.snap(self.gain_norm);
        self.master_sm.snap(self.master_norm);
        self.sag_sm.snap(self.sag_norm);
        self.sag_env = 0.0;
        for c in &mut self.ch {
            c.reset();
        }
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let prof = VoicingProfile::for_voicing(self.voicing);

        let os_sr = self.sr * 4.0;
        let cat_atk = 1.0 - (-1.0 / (0.002 * os_sr).max(1.0)).exp();
        let cat_rel = 1.0 - (-1.0 / (0.045 * os_sr).max(1.0)).exp();
        let sag_atk = 1.0 - (-1.0 / (0.014 * self.sr).max(1.0)).exp();
        let sag_rel = 1.0 - (-1.0 / (0.140 * self.sr).max(1.0)).exp();
        let flux_c = 1.0 - (-1.0 / (0.004 * self.sr * 2.0).max(1.0)).exp();
        let lag_c = 1.0 - (-1.0 / (0.0012 * self.sr * 2.0).max(1.0)).exp();

        for i in 0..n {
            let gain = self.gain_sm.next();
            let master = self.master_sm.next();
            let sag = self.sag_sm.next();

            let input_drive = 0.35 + gain * gain * 3.8;
            let power_drive = (0.4 + master * 1.8) * prof.ot_drive;
            let b_plus = (1.0 - 0.38 * sag * self.sag_env.min(1.5)).max(0.52);

            let mut max_pwr_draw = 0.0_f32;

            for ch_idx in 0..2 {
                let c = &mut self.ch[ch_idx];
                let x_in = if ch_idx == 0 { left[i] } else { right[i] } * input_drive;

                // Cascaded 12AX7 triode preamp stages, 4x oversampled
                let stages = &mut c.stages;
                let mut x = c.pre_os.process_sample(x_in, |mut v| {
                    for s in 0..prof.stages {
                        v = stages[s].tick(
                            v,
                            prof.stage_gains[s],
                            prof.stage_bias[s],
                            b_plus,
                            cat_atk,
                            cat_rel,
                        );
                    }
                    v
                });

                // Passive 3-band tone stack + power-amp presence
                x = c.ts_bass.tick(x);
                x = c.ts_mid.tick(x);
                x = c.ts_treble.tick(x);
                x = c.presence.tick(x);

                max_pwr_draw = max_pwr_draw.max((x * power_drive).abs());

                // 2x oversampled push-pull power stage + physical output-transformer hysteresis
                let mut flux = c.ot_flux;
                let mut mag = c.ot_mag;
                let ot_out = c.ot_os.process_sample(x * power_drive, |s| {
                    tick_ot_hysteresis(s, b_plus, &mut flux, &mut mag, flux_c, lag_c)
                });
                c.ot_flux = flux;
                c.ot_mag = mag;

                let ot_clean = c.ot_dc.tick(ot_out);
                let out = c.spk_imp.tick(ot_clean) * prof.out_trim * (0.35 + master * 1.15);
                if ch_idx == 0 {
                    left[i] = out;
                } else {
                    right[i] = out;
                }
            }

            // Update shared B+ power-supply sag envelope
            let sc = if max_pwr_draw > self.sag_env {
                sag_atk
            } else {
                sag_rel
            };
            self.sag_env = flush_denormal(self.sag_env + (max_pwr_draw - self.sag_env) * sc);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_signal(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0; n];
        let mut r = vec![0.0; n];
        for i in 0..n {
            let t = i as f32 / 48000.0;
            l[i] = 0.4 * (2.0 * core::f32::consts::PI * 220.0 * t).sin();
            r[i] = 0.4 * (2.0 * core::f32::consts::PI * 330.0 * t).sin();
        }
        (l, r)
    }

    #[test]
    fn noise_gate_stability_and_bypass() {
        let mut gate = NoiseGate::new(48000.0);
        gate.set_control("threshold", 0.75); // -20 dB
        let (orig_l, orig_r) = test_signal(1024);

        // Bypass check
        gate.set_control("bypass", 1.0);
        assert!(gate.bypassed());
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        gate.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        // Active check: very quiet signal should be attenuated
        gate.set_control("bypass", 0.0);
        let mut ql = vec![1e-4; 2048];
        let mut qr = vec![1e-4; 2048];
        gate.process(&mut ql, &mut qr);
        assert!(ql.iter().all(|x| x.is_finite()));
        assert!(ql[2047].abs() < 1e-5);
    }

    #[test]
    fn pedal_drive_all_modes_finite_and_bypass() {
        let mut pedal = PedalDrive::new(48000.0);
        let (orig_l, orig_r) = test_signal(512);

        pedal.set_bypassed(true);
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        pedal.process(&mut l, &mut r);
        assert_eq!(l, orig_l);

        pedal.set_bypassed(false);
        for m in [0.0, 0.34, 0.67, 1.0] {
            pedal.reset();
            pedal.set_control("mode", m);
            pedal.set_control("drive", 0.9);
            let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
            pedal.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 10.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 10.0));
        }
    }

    #[test]
    fn pedal_drive_wdf_rc_diode_hf_compression() {
        let sr = 48000.0;
        let dp = DiodeParams::for_mode(1); // Asymmetric Tube Screamer with Cp = 3.3 nF
        let wdf = WdfRcDiodeCoeffs::new(&dp, sr * 2.0);

        let measure_rms = |freq_hz: f32| -> f32 {
            let mut prev_v = 0.0_f32;
            let mut b_c = 0.0_f32;
            let n = 4096;
            let mut sum_sq = 0.0_f32;
            for i in 0..n {
                let x = 2.0 * (2.0 * core::f32::consts::PI * freq_hz * i as f32 / (sr * 2.0)).sin();
                let y = tick_wdf_rc_diode(x, &mut prev_v, &mut b_c, &dp, &wdf);
                assert!(y.is_finite());
                if i >= n / 2 {
                    sum_sq += y * y;
                }
            }
            (sum_sq / (n / 2) as f32).sqrt()
        };

        let low_rms = measure_rms(400.0);
        let high_rms = measure_rms(12_000.0);
        assert!(
            high_rms < low_rms * 0.9,
            "WDF parallel capacitor Cp should dynamically compress HF ({high_rms}) vs LF ({low_rms})"
        );
    }

    #[test]
    fn wright_omega_wdf_diode_accuracy_passivity_and_no_clamp() {
        // 1. Verify D'Angelo (2019) Wright-Omega identity: ω(x) + ln(ω(x)) == x
        for &x in &[-15.0_f32, -8.0, -3.5, -3.34, -1.0, 0.0, 1.0, 4.0, 7.99, 8.0, 20.0, 100.0, 1000.0] {
            let w = wright_omega_f32(x);
            assert!(w.is_finite() && w > 0.0, "ω({x}) must be finite and positive, got {w}");
            let residual = (w + w.ln() - x).abs();
            let tol = 1e-4_f32.max(1e-5 * x.abs());
            assert!(
                residual < tol,
                "ω({x}) = {w}, residual |ω + ln(ω) - x| = {residual} >= {tol}"
            );
        }

        // 2. Verify unconditional WDF passivity (|b_d| <= |a_d|) and monotonic logarithmic
        //    growth with zero artificial clamping even at extreme drive (10 V .. 1000 V).
        let sr = 48_000.0;
        for mode in [0, 2, 3] {
            let dp = DiodeParams::for_mode(mode);
            let wdf = WdfRcDiodeCoeffs::new(&dp, sr * 8.0);
            let mut prev_pos = -1.0_f32;
            for &vs in &[0.0_f32, 0.1, 0.5, 2.0, 10.0, 100.0, 1000.0] {
                let mut prev_v = 0.0;
                let mut b_c = 0.0;
                let a_d = wdf.gamma_1 * vs;
                let v = tick_wdf_rc_diode(vs, &mut prev_v, &mut b_c, &dp, &wdf);
                let b_d = 2.0 * v - a_d;
                assert!(v.is_finite() && b_c.is_finite());
                assert!(
                    b_d.abs() <= a_d.abs() + 1e-6,
                    "mode {mode} violated WDF passivity at Vs={vs}: |b_d|={} > |a_d|={}",
                    b_d.abs(),
                    a_d.abs()
                );
                if vs > 0.0 {
                    assert!(
                        v > prev_pos,
                        "mode {mode} clamped/froze at Vs={vs}: v={v} <= prev={prev_pos}"
                    );
                }
                prev_pos = v;
            }
        }
    }

    #[test]
    fn tube_amp_all_voicings_finite_and_bypass() {
        let mut amp = TubeAmp::new(48000.0);
        let (orig_l, orig_r) = test_signal(512);

        amp.set_control("bypass", 1.0);
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        amp.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        amp.set_control("bypass", 0.0);
        amp.set_control("gain", 0.85);
        amp.set_control("sag", 0.8);
        for idx in 0..8 {
            let v = idx as f32 / 7.0;
            amp.reset();
            amp.set_control("voicing", v);
            let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
            amp.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 10.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 10.0));
        }
    }

    #[test]
    fn triode_stage_c1_continuous_and_clean_small_signal() {
        // 1. Exact C1 derivative continuity at v = 0
        let eps = 1e-4_f32;
        let slope_pos = (triode_transfer(eps) - triode_transfer(0.0)) / eps;
        let slope_neg = (triode_transfer(0.0) - triode_transfer(-eps)) / eps;
        assert!(
            (slope_pos - slope_neg).abs() < 1e-4,
            "slope discontinuity at v=0: pos={slope_pos}, neg={slope_neg}"
        );
        assert!(
            (slope_pos - 1.0).abs() < 1e-4 && (slope_neg - 1.0).abs() < 1e-4,
            "expected unity small-signal slope at v=0, got pos={slope_pos}, neg={slope_neg}"
        );

        // 2. Exact quiescent DC cancellation for non-zero base_bias
        let mut stage = TriodeStage::new();
        let dc = stage.tick(0.0, 2.0, 0.18, 1.0, 0.01, 0.001);
        assert!(
            dc.abs() < 1e-6,
            "expected zero quiescent DC, got {dc}"
        );

        // 3. Small-signal -30 dBFS sine crossing v = 0 has clean THD (no crossover kink)
        let mut stage = TriodeStage::new();
        let sr = 48000.0_f32;
        let freq = 1000.0_f32;
        let amp = 10.0_f32.powf(-30.0 / 20.0); // -30 dBFS (~0.03162)
        let n = 4800usize; // exact integer number of 1 kHz cycles (100 cycles)
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = amp * (2.0 * core::f32::consts::PI * freq * i as f32 / sr).sin();
            out.push(stage.tick(x, 1.0, 0.0, 1.0, 0.01, 0.001));
        }
        // Compute fundamental (1 kHz) amplitude and total RMS via DFT projection
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut total_sq = 0.0_f64;
        for (i, &y) in out.iter().enumerate() {
            let ph = 2.0 * core::f64::consts::PI * freq as f64 * i as f64 / sr as f64;
            re += y as f64 * ph.cos();
            im += y as f64 * ph.sin();
            total_sq += (y as f64) * (y as f64);
        }
        let fund_amp = 2.0 * (re * re + im * im).sqrt() / n as f64;
        let fund_rms_sq = 0.5 * fund_amp * fund_amp;
        let total_rms_sq = total_sq / n as f64;
        let dist_rms = (total_rms_sq - fund_rms_sq).max(0.0).sqrt();
        let thd = dist_rms / fund_rms_sq.sqrt();
        assert!(
            thd < 1e-3,
            "expected clean small-signal THD (< 0.1%) at -30 dBFS, got {:.4}%",
            thd * 100.0
        );
    }

    #[test]
    fn output_transformer_hysteresis_bounded_lf_compressive_and_asymmetric() {
        let os_sr = 96_000.0_f32;
        let flux_c = 1.0 - (-1.0 / (0.004 * os_sr)).exp();
        let lag_c = 1.0 - (-1.0 / (0.0012 * os_sr)).exp();
        let b_plus = 1.0_f32;

        // 1. Drive a 60 Hz heavy sine through the OT core and verify:
        //    (a) finite, bounded output with LF compression (no backwards boost > b_plus)
        //    (b) distinct hysteresis loop: rising vs falling zero-crossing / midpoint differs
        //    (c) asymmetric iron-core remanence between +peak and -peak
        let freq = 60.0_f32;
        let period = (os_sr / freq) as usize; // 1600 samples per cycle
        let n = period * 4;
        let mut flux = 0.0_f32;
        let mut mag = 0.0_f32;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let s = 1.4 * (2.0 * core::f32::consts::PI * freq * i as f32 / os_sr).sin();
            let y = tick_ot_hysteresis(s, b_plus, &mut flux, &mut mag, flux_c, lag_c);
            assert!(y.is_finite() && y.abs() < 1.2, "OT hysteresis out of bounds: {y}");
            out.push(y);
        }

        // Steady-state last cycle
        let cyc = &out[n - period..];
        let pos_peak = cyc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let neg_peak = cyc.iter().copied().fold(f32::INFINITY, f32::min);
        // Core compresses LF peaks strictly below the raw tanh(1.4) = 0.885 tube rail
        let raw_tube_peak = fast_tanh(1.4);
        assert!(
            pos_peak < raw_tube_peak && (-neg_peak) < raw_tube_peak,
            "OT core should compress heavy LF (pos={pos_peak:.4}, neg={neg_peak:.4}) below raw tube peak {raw_tube_peak:.4}"
        );
        // Asymmetric remanence: +peak and |-peak| differ distinctly
        assert!(
            (pos_peak - (-neg_peak)).abs() > 0.01,
            "expected distinct asymmetric hysteresis response between +peak ({pos_peak:.4}) and -peak ({neg_peak:.4})"
        );
        // Hysteresis loop width: rising vs falling at identical instantaneous input s = sin(pi/4)
        let i_rise = period / 8; // 45 deg (rising)
        let i_fall = (3 * period) / 8; // 135 deg (falling, same input s)
        assert!(
            (cyc[i_rise] - cyc[i_fall]).abs() > 0.01,
            "expected distinct rising ({:.4}) vs falling ({:.4}) hysteresis loop path",
            cyc[i_rise],
            cyc[i_fall]
        );
    }

    #[test]
    fn pedal_drive_klon_clean_blend_and_big_muff_1khz_scoop_and_aliasing() {
        let sr = 48_000.0_f32;

        // 1. Mode 4 (Klon Centaur): low drive preserves high clean transient linearity (low THD)
        let mut klon = PedalDrive::new(sr);
        klon.set_pedal_mode(PedalMode::KlonCentaur);
        assert_eq!(klon.mode(), 4);
        klon.set_control("drive", 0.05);
        klon.set_control("tone", 0.50);
        klon.set_control("level", 0.55);
        klon.set_control("mix", 1.0);
        klon.reset();

        let n = 8192usize;
        let f_test = 1000.0_f32;
        let mut kl: Vec<f32> = (0..n)
            .map(|i| 0.20 * (2.0 * core::f32::consts::PI * f_test * i as f32 / sr).sin())
            .collect();
        let mut kr = kl.clone();
        klon.process(&mut kl, &mut kr);
        assert!(kl.iter().all(|x| x.is_finite() && x.abs() < 6.0));
        // Measure fundamental vs total energy in steady state (clean blend keeps THD very low)
        let ss = &kl[n / 2..];
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut tot_sq = 0.0_f64;
        for (i, &y) in ss.iter().enumerate() {
            let ph = 2.0 * core::f64::consts::PI * f_test as f64 * i as f64 / sr as f64;
            re += y as f64 * ph.cos();
            im += y as f64 * ph.sin();
            tot_sq += (y as f64) * (y as f64);
        }
        let fund_amp = 2.0 * (re * re + im * im).sqrt() / ss.len() as f64;
        let fund_sq = 0.5 * fund_amp * fund_amp;
        let avg_sq = tot_sq / ss.len() as f64;
        let clean_ratio = (fund_sq / avg_sq.max(1e-18)).sqrt();
        assert!(
            clean_ratio > 0.96,
            "Klon at low drive should preserve clean transient blend (fund/total={clean_ratio:.4})"
        );

        // 2. Mode 5 (Big Muff Pi): iconic ~1 kHz passive mid-scoop at tone = 0.5
        let measure_muff_rms = |freq: f32| -> f32 {
            let mut muff = PedalDrive::new(sr);
            muff.set_pedal_mode(PedalMode::BigMuffPi);
            muff.set_control("drive", 0.10); // small-signal probe for tone stack shape
            muff.set_control("tone", 0.50);
            muff.set_control("level", 0.55);
            muff.set_control("mix", 1.0);
            muff.reset();
            let mut ml: Vec<f32> = (0..n)
                .map(|i| 0.015 * (2.0 * core::f32::consts::PI * freq * i as f32 / sr).sin())
                .collect();
            let mut mr = ml.clone();
            muff.process(&mut ml, &mut mr);
            assert!(ml.iter().all(|x| x.is_finite()));
            (ml[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt()
        };
        let rms_200 = measure_muff_rms(200.0);
        let rms_1k = measure_muff_rms(1000.0);
        let rms_4k5 = measure_muff_rms(4500.0);
        let scoop_lo_db = lin_to_db(rms_1k / rms_200.max(1e-12));
        let scoop_hi_db = lin_to_db(rms_1k / rms_4k5.max(1e-12));
        assert!(
            scoop_lo_db < -4.0 && scoop_hi_db < -3.0,
            "Big Muff Pi tone=0.5 should exhibit iconic ~1 kHz mid-scoop: vs 200 Hz = {scoop_lo_db:.2} dB, vs 4.5 kHz = {scoop_hi_db:.2} dB"
        );

        // 3. Mode 5 (Big Muff Pi) 5 kHz high-drive aliasing < -70 dBc
        let mut muff_hi = PedalDrive::new(sr);
        muff_hi.set_pedal_mode(PedalMode::BigMuffPi);
        muff_hi.set_control("drive", 0.85);
        muff_hi.set_control("tone", 0.65);
        muff_hi.reset();
        let n_al = 8192usize;
        let f0 = 5000.0_f64;
        let mut al_l: Vec<f32> = (0..n_al)
            .map(|i| (0.35 * (2.0 * core::f64::consts::PI * f0 * i as f64 / sr as f64).sin()) as f32)
            .collect();
        let mut al_r = al_l.clone();
        muff_hi.process(&mut al_l, &mut al_r);
        let win_s = &al_l[n_al / 2..];
        let m = win_s.len();
        let goertzel_pow = |freq: f64| -> f64 {
            let w = 2.0 * core::f64::consts::PI * freq / sr as f64;
            let (mut r_acc, mut i_acc) = (0.0_f64, 0.0_f64);
            for (i, &s) in win_s.iter().enumerate() {
                let win = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / m as f64).cos();
                let sw = s as f64 * win;
                r_acc += sw * (w * i as f64).cos();
                i_acc += sw * (w * i as f64).sin();
            }
            r_acc * r_acc + i_acc * i_acc
        };
        let fund_p = goertzel_pow(5000.0);
        // Check worst folded aliases of 5 kHz at 48 kHz: 5*5k=25k->23k, 6*5k=30k->18k, 7*5k=35k->13k, 8*5k=40k->8k, 9*5k=45k->3k
        let alias_p = goertzel_pow(3000.0) + goertzel_pow(8000.0) + goertzel_pow(13000.0) + goertzel_pow(18000.0);
        let alias_dbc = 10.0 * (alias_p / fund_p.max(1e-24)).log10();
        assert!(
            alias_dbc < -70.0,
            "Big Muff Pi 5 kHz aliasing should be < -70 dBc, got {alias_dbc:.1} dBc"
        );
    }

    #[test]
    fn speaker_impedance_produces_95hz_resonance_and_hf_inductance_lift() {
        let sr = 48_000.0_f32;
        let amp_default = TubeAmp::new(sr);
        assert!((amp_default.speaker_impedance_depth() - 0.35).abs() < 1e-6);

        let measure_rms = |depth: f32, freq: f32| -> f32 {
            let mut amp = TubeAmp::new(sr);
            amp.set_control("voicing", 0.0); // Clean voicing
            amp.set_control("gain", 0.15); // Small-signal linear probe
            amp.set_control("bass", 0.50);
            amp.set_control("mid", 0.50);
            amp.set_control("treble", 0.50);
            amp.set_control("presence", 0.50);
            amp.set_control("sag", 0.0);
            amp.set_control("master", 0.50);
            amp.set_speaker_impedance_depth(depth);
            amp.reset();

            let n = 8192usize;
            let mut l: Vec<f32> = (0..n)
                .map(|i| 0.02 * (2.0 * core::f32::consts::PI * freq * i as f32 / sr).sin())
                .collect();
            let mut r = l.clone();
            amp.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite()));
            (l[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt()
        };

        // Measure relative boost vs flat depth=0.0 at 95 Hz (cabinet resonance),
        // 450 Hz (mid reference), and 4500 Hz (voice-coil inductance HF lift).
        let base_95 = measure_rms(0.0, 95.0);
        let base_450 = measure_rms(0.0, 450.0);
        let base_4500 = measure_rms(0.0, 4500.0);

        let full_95 = measure_rms(1.0, 95.0);
        let full_450 = measure_rms(1.0, 450.0);
        let full_4500 = measure_rms(1.0, 4500.0);

        let def_95 = measure_rms(0.35, 95.0);
        let def_450 = measure_rms(0.35, 450.0);
        let def_4500 = measure_rms(0.35, 4500.0);

        let res_boost_full_db =
            lin_to_db((full_95 / base_95.max(1e-12)) / (full_450 / base_450.max(1e-12)));
        let hf_lift_full_db =
            lin_to_db((full_4500 / base_4500.max(1e-12)) / (full_450 / base_450.max(1e-12)));
        let res_boost_def_db =
            lin_to_db((def_95 / base_95.max(1e-12)) / (def_450 / base_450.max(1e-12)));
        let hf_lift_def_db =
            lin_to_db((def_4500 / base_4500.max(1e-12)) / (def_450 / base_450.max(1e-12)));

        assert!(
            res_boost_full_db > 4.0 && res_boost_def_db > 1.2,
            "SpeakerImpedance should boost 95 Hz cabinet resonance: full={res_boost_full_db:.2} dB, default={res_boost_def_db:.2} dB"
        );
        assert!(
            hf_lift_full_db > 3.0 && hf_lift_def_db > 0.9,
            "SpeakerImpedance should lift HF voice-coil inductance > 1.8 kHz: full={hf_lift_full_db:.2} dB, default={hf_lift_def_db:.2} dB"
        );
    }

    #[test]
    fn turbo_rat_led_mode_produces_finite_harmonic_crunch() {
        let mut pedal = PedalDrive::new(48_000.0);
        pedal.set_pedal_mode(PedalMode::TurboRatLed);
        pedal.set_control("drive", 0.7);
        pedal.set_control("tone", 0.6);
        let mut l: Vec<f32> = (0..1024)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut r = l.clone();
        pedal.process(&mut l, &mut r);
        assert!(l.iter().all(|x| x.is_finite()));
        assert!(l[256..].iter().any(|x| x.abs() > 0.05));
    }
}
