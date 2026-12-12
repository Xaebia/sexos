//! SYMP Dynamics — Studio-Grade 5-Engine Dynamics Processor (`fx_dynamics.rs`).
//!
//! Clean-room, zero-external-dependency, zero-allocation stereo dynamics suite implementing
//! `symp_model::SympEffect`:
//!
//! - `DynamicsMode::FetFast`: Ultra-fast feedback FET peak limiter (`attack 0.02..30 ms`,
//!   `release 20..800 ms`), soft-knee + odd-harmonic ADAA1 transformer saturation, and
//!   **All-Buttons-In** bias mode for aggressive pumping & harmonic grit.
//! - `DynamicsMode::OptoSmooth`: Dual-stage asymmetric program-dependent optical release filter
//!   (fast ~50 ms initial recovery + slow 0.6–2.0 s memory tail that remembers prior gain
//!   reduction) + warm tube makeup stage.
//! - `DynamicsMode::FetIntoOpto`: Classic serial vocal/instrument chain — fast FET catches
//!   transient peaks before smooth optical leveling shapes overall body.
//! - `DynamicsMode::VcaBusGlue`: Stereo-linked feed-forward VCA bus compressor with 2nd-order
//!   sidechain HPF (`20..250 Hz`), program-dependent auto-release, and parallel dry/wet blend.
//! - `DynamicsMode::UpwardReverse`: Inverted gain computer boosting quiet room tails and
//!   harmonic detail below threshold while leaving transient peaks untouched.
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies, strict 0 heap allocations in `process_stereo()`, `set_param()`,
//!   `load_preset()`, `reset()`, `set_sample_rate()`.
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * sr))`) across 44.1..192 kHz.
//! - Overflow-safe ADAA1 `tanh` saturation, bit-deterministic, finite & bounded (`|out| <= 1.0`).

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{LN_2, PI, TAU};
use symp_model::{ParamSpec, PresetMeta, SympEffect};

pub const DYNAMICS_PARAM_COUNT: usize = 16;
pub const DYNAMICS_PRESET_COUNT: usize = 12;

/// Five distinct studio dynamics topologies selectable on `SympDynamics`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynamicsMode {
    /// Fast feedback FET peak limiter with optional All-Buttons-In bias grit.
    FetFast = 0,
    /// Dual-stage program-dependent optical leveler with warm tube makeup.
    OptoSmooth = 1,
    /// Serial chain: fast FET peak catcher feeding smooth optical leveler.
    FetIntoOpto = 2,
    /// Stereo-linked VCA mix-bus compressor with sidechain HPF and auto-release.
    VcaBusGlue = 3,
    /// Reverse compression / upward expander boosting quiet tails below threshold.
    UpwardReverse = 4,
}

impl DynamicsMode {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::FetFast,
            1 => Self::OptoSmooth,
            2 => Self::FetIntoOpto,
            3 => Self::VcaBusGlue,
            _ => Self::UpwardReverse,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Complete 16-parameter control surface for `SympDynamics`.
pub const DYNAMICS_PARAM_SPECS: [ParamSpec; DYNAMICS_PARAM_COUNT] = [
    ParamSpec::new(0, "Mode", "Engine", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(1, "Threshold dB", "Detector", -48.0, 0.0, -18.0, "dB", false),
    ParamSpec::new(2, "Ratio", "Detector", 1.0, 20.0, 4.0, ":1", false),
    ParamSpec::new(3, "Attack ms", "Envelope", 0.02, 30.0, 1.5, "ms", false),
    ParamSpec::new(4, "Release ms", "Envelope", 20.0, 800.0, 140.0, "ms", false),
    ParamSpec::new(5, "Knee dB", "Detector", 0.0, 18.0, 4.0, "dB", false),
    ParamSpec::new(6, "All-Buttons Mode", "FET", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(7, "Opto Peak Reduction", "Opto", 0.0, 1.0, 0.45, "%", false),
    ParamSpec::new(8, "Sidechain HPF Hz", "Sidechain", 20.0, 250.0, 60.0, "Hz", false),
    ParamSpec::new(9, "Stereo Link", "Sidechain", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(10, "Tube/FET Drive", "Color", 0.0, 1.0, 0.25, "%", false),
    ParamSpec::new(11, "Makeup Gain dB", "Output", -12.0, 24.0, 0.0, "dB", false),
    ParamSpec::new(12, "Auto-Release", "Envelope", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(13, "Mix (Parallel)", "Output", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(14, "Ceiling Limiter", "Output", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(15, "Output Gain", "Output", 0.0, 1.5, 1.0, "x", false),
];

/// Factory preset descriptor for `SympDynamics`.
#[derive(Debug, Clone, Copy)]
pub struct DynamicsPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub params: [f32; DYNAMICS_PARAM_COUNT],
}

/// 12 trademark-free studio factory presets covering all 5 dynamics engines.
pub const DYNAMICS_PRESETS: [DynamicsPreset; DYNAMICS_PRESET_COUNT] = [
    DynamicsPreset {
        name: "Vocal Chain Classic",
        category: "Vocal",
        author: "SYMP Studio",
        // Mode, Thr, Ratio, Atk, Rel, Knee, AllBtn, OptoPR, ScHpf, Link, Drive, Makeup, AutoRel, Mix, Ceil, Out
        params: [2.0, -18.0, 4.0, 0.8, 120.0, 4.0, 0.0, 0.48, 80.0, 1.0, 0.28, 4.0, 1.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Fast FET Drum Smash",
        category: "Drums",
        author: "SYMP Studio",
        params: [0.0, -22.0, 8.0, 0.15, 75.0, 3.0, 0.0, 0.0, 55.0, 0.85, 0.45, 6.0, 0.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "All-Buttons Room Crush",
        category: "Drums",
        author: "SYMP Studio",
        params: [0.0, -24.0, 12.0, 0.08, 65.0, 2.0, 1.0, 0.0, 40.0, 1.0, 0.72, 7.5, 0.0, 0.68, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Silky Optical Leveler",
        category: "Vocal",
        author: "SYMP Studio",
        params: [1.0, -16.0, 3.5, 8.0, 260.0, 8.0, 0.0, 0.58, 70.0, 1.0, 0.35, 3.5, 1.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Warm Bass Opto",
        category: "Bass",
        author: "SYMP Studio",
        params: [1.0, -20.0, 4.5, 10.0, 220.0, 6.0, 0.0, 0.62, 45.0, 1.0, 0.42, 4.5, 1.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Mix Bus Glue",
        category: "Bus",
        author: "SYMP Studio",
        params: [3.0, -14.0, 2.5, 10.0, 180.0, 6.0, 0.0, 0.0, 95.0, 1.0, 0.18, 2.0, 1.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "New York Parallel Punch",
        category: "Drums",
        author: "SYMP Studio",
        params: [3.0, -26.0, 8.0, 2.5, 90.0, 3.0, 0.0, 0.0, 65.0, 1.0, 0.32, 8.0, 0.0, 0.45, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Acoustic Guitar Sparkle",
        category: "Instrument",
        author: "SYMP Studio",
        params: [2.0, -16.0, 3.0, 2.0, 150.0, 6.0, 0.0, 0.35, 110.0, 0.9, 0.20, 2.5, 1.0, 0.85, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Room Tail Bloom",
        category: "Creative",
        author: "SYMP Studio",
        params: [4.0, -12.0, 3.5, 4.0, 200.0, 6.0, 0.0, 0.0, 60.0, 1.0, 0.15, 0.0, 0.0, 0.80, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Reverse Drum Ambience",
        category: "Creative",
        author: "SYMP Studio",
        params: [4.0, -10.0, 5.5, 2.0, 140.0, 4.0, 0.0, 0.0, 85.0, 1.0, 0.25, 0.0, 0.0, 0.72, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Mastering Gentle Glue",
        category: "Mastering",
        author: "SYMP Studio",
        params: [3.0, -11.0, 1.6, 18.0, 240.0, 10.0, 0.0, 0.0, 110.0, 1.0, 0.10, 1.2, 1.0, 1.0, 1.0, 1.0],
    },
    DynamicsPreset {
        name: "Broadcast Announcer",
        category: "Vocal",
        author: "SYMP Studio",
        params: [2.0, -22.0, 6.0, 0.35, 95.0, 3.0, 0.0, 0.65, 100.0, 1.0, 0.38, 6.5, 1.0, 1.0, 1.0, 1.0],
    },
];

// ---------------------------------------------------------------------------
// Internal zero-alloc DSP helpers
// ---------------------------------------------------------------------------

/// Overflow-safe First-Order Antiderivative Anti-Aliasing (ADAA1) for `tanh(x)`.
#[derive(Debug, Clone, Copy)]
struct Adaa1Tanh {
    x1: f32,
    f1_x1: f32,
}

impl Adaa1Tanh {
    const fn new() -> Self {
        Self { x1: 0.0, f1_x1: 0.0 }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.f1_x1 = 0.0;
    }

    #[inline]
    fn antiderivative(x: f32) -> f32 {
        let ax = x.abs();
        ax + (-2.0 * ax).exp().ln_1p() - LN_2
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let f1_x = Self::antiderivative(x);
        let dx = x - self.x1;
        let y = if dx.abs() < 1e-5 {
            (0.5 * (x + self.x1)).tanh()
        } else {
            (f1_x - self.f1_x1) / dx
        };
        self.x1 = x;
        self.f1_x1 = f1_x;
        y
    }
}

/// Sample-rate-invariant 1-pole DC blocker.
#[derive(Debug, Clone, Copy)]
struct DcBlocker {
    r: f32,
    x1: f32,
    y1: f32,
}

impl DcBlocker {
    fn new(sr: f32) -> Self {
        let r = (-TAU * 12.0 / sr.max(8000.0)).exp().clamp(0.90, 0.9999);
        Self { r, x1: 0.0, y1: 0.0 }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.r = (-TAU * 12.0 / sr.max(8000.0)).exp().clamp(0.90, 0.9999);
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// 2nd-order TPT Zero-Delay-Feedback Highpass Filter for sidechain conditioning.
#[derive(Debug, Clone, Copy)]
struct SidechainHpf {
    ic1: f32,
    ic2: f32,
}

impl SidechainHpf {
    const fn new() -> Self {
        Self { ic1: 0.0, ic2: 0.0 }
    }

    fn clear(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, fc_hz: f32, sr: f32) -> f32 {
        let fc = fc_hz.clamp(20.0, (sr * 0.4).min(250.0));
        let g = (PI * fc / sr).tan();
        let k = 1.4142135; // Butterworth Q = 0.7071
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        x - k * v1 - v2
    }
}

#[inline]
fn coeff_from_ms(ms: f32, sr: f32) -> f32 {
    let tau_s = (ms * 0.001).max(1e-5);
    (-1.0 / (tau_s * sr.max(8000.0))).exp().clamp(0.0, 0.99999)
}

#[inline]
fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-6).log10()
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

/// Smooth soft-knee downward gain computer returning positive gain reduction in dB.
#[inline]
fn compute_downward_gr_db(level_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    let r = ratio.max(1.0);
    let slope = 1.0 - 1.0 / r;
    let over = level_db - threshold_db;
    if knee_db <= 0.01 {
        if over > 0.0 {
            over * slope
        } else {
            0.0
        }
    } else {
        let half_k = 0.5 * knee_db;
        if over <= -half_k {
            0.0
        } else if over >= half_k {
            over * slope
        } else {
            let t = over + half_k;
            (t * t) / (2.0 * knee_db) * slope
        }
    }
}

/// Smooth soft-knee upward expansion gain computer returning positive boost in dB.
/// Boosts quiet tails below `threshold_db` while leaving peaks above threshold untouched,
/// with a gentle noise-floor taper below -54 dB so silence is never amplified.
#[inline]
fn compute_upward_boost_db(level_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    if level_db <= -72.0 {
        return 0.0;
    }
    // Smooth gate fade from -72 dB (0.0) to -52 dB (1.0)
    let floor_fade = ((level_db + 72.0) / 20.0).clamp(0.0, 1.0);
    let floor_weight = floor_fade * floor_fade * (3.0 - 2.0 * floor_fade);

    let r = ratio.max(1.0);
    let slope = 1.0 - 1.0 / r;
    let under = threshold_db - level_db;
    let raw_boost = if knee_db <= 0.01 {
        if under > 0.0 {
            under * slope
        } else {
            0.0
        }
    } else {
        let half_k = 0.5 * knee_db;
        if under <= -half_k {
            0.0
        } else if under >= half_k {
            under * slope
        } else {
            let t = under + half_k;
            (t * t) / (2.0 * knee_db) * slope
        }
    };
    (raw_boost * floor_weight).clamp(0.0, 24.0)
}

/// Safety ceiling limiter guaranteeing `|y| <= 1.0` with smooth knee above 0.90.
#[inline]
fn ceiling_limit(x: f32, enabled: bool) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if enabled {
        if ax <= 0.88 {
            x
        } else {
            let over = (ax - 0.88) / 0.11;
            x.signum() * (0.88 + 0.11 * over.tanh())
        }
    } else if ax <= 0.96 {
        x
    } else {
        let over = (ax - 0.96) / 0.04;
        x.signum() * (0.96 + 0.04 * over.tanh())
    }
}

// ---------------------------------------------------------------------------
// SympDynamics Processor
// ---------------------------------------------------------------------------

/// Studio-grade 5-engine stereo dynamics processor implementing `SympEffect`.
#[derive(Debug, Clone)]
pub struct SympDynamics {
    sample_rate: f32,
    params: [f32; DYNAMICS_PARAM_COUNT],

    // Sidechain HPF (L/R)
    sc_hpf_l: SidechainHpf,
    sc_hpf_r: SidechainHpf,

    // FET feedback stage state (L/R)
    fet_fb_l: f32,
    fet_fb_r: f32,
    fet_gr_l: f32,
    fet_gr_r: f32,
    fet_auto_slow_l: f32,
    fet_auto_slow_r: f32,

    // Optical dual-stage memory cell state (L/R)
    opto_fast_l: f32,
    opto_fast_r: f32,
    opto_slow_l: f32,
    opto_slow_r: f32,
    opto_mem_l: f32,
    opto_mem_r: f32,

    // VCA / Upward detector state (L/R)
    vca_gr_l: f32,
    vca_gr_r: f32,
    vca_slow_l: f32,
    vca_slow_r: f32,
    up_env_l: f32,
    up_env_r: f32,

    // Saturation & DC blocking
    sat_fet_l: Adaa1Tanh,
    sat_fet_r: Adaa1Tanh,
    sat_tube_l: Adaa1Tanh,
    sat_tube_r: Adaa1Tanh,
    dc_l: DcBlocker,
    dc_r: DcBlocker,

    // Metering
    last_gr_db: f32,
}

impl SympDynamics {
    /// Construct a new `SympDynamics` processor at `sample_rate` Hz (loaded with preset 0).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut defaults = [0.0; DYNAMICS_PARAM_COUNT];
        let mut i = 0;
        while i < DYNAMICS_PARAM_COUNT {
            defaults[i] = DYNAMICS_PARAM_SPECS[i].default;
            i += 1;
        }
        let mut fx = Self {
            sample_rate: sr,
            params: defaults,
            sc_hpf_l: SidechainHpf::new(),
            sc_hpf_r: SidechainHpf::new(),
            fet_fb_l: 0.0,
            fet_fb_r: 0.0,
            fet_gr_l: 0.0,
            fet_gr_r: 0.0,
            fet_auto_slow_l: 0.0,
            fet_auto_slow_r: 0.0,
            opto_fast_l: 0.0,
            opto_fast_r: 0.0,
            opto_slow_l: 0.0,
            opto_slow_r: 0.0,
            opto_mem_l: 0.0,
            opto_mem_r: 0.0,
            vca_gr_l: 0.0,
            vca_gr_r: 0.0,
            vca_slow_l: 0.0,
            vca_slow_r: 0.0,
            up_env_l: 0.0,
            up_env_r: 0.0,
            sat_fet_l: Adaa1Tanh::new(),
            sat_fet_r: Adaa1Tanh::new(),
            sat_tube_l: Adaa1Tanh::new(),
            sat_tube_r: Adaa1Tanh::new(),
            dc_l: DcBlocker::new(sr),
            dc_r: DcBlocker::new(sr),
            last_gr_db: 0.0,
        };
        fx.load_preset(0);
        fx
    }

    /// Current active dynamics topology.
    #[inline]
    pub fn mode(&self) -> DynamicsMode {
        DynamicsMode::from_index(self.params[0].round() as usize)
    }

    /// Latest gain reduction (positive dB = attenuation, negative dB = upward boost).
    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    #[inline]
    fn process_fet_stage(
        &mut self,
        in_l: f32,
        in_r: f32,
        sc_l: f32,
        sc_r: f32,
    ) -> (f32, f32, f32) {
        let sr = self.sample_rate;
        let all_buttons = self.params[6] >= 0.5;
        let link = self.params[9];
        let drive = self.params[10];
        let auto_rel = self.params[12] >= 0.5;

        // Feedback topology mixes 65% previous stage output + 35% sidechain input
        let det_l = (0.65 * self.fet_fb_l.abs() + 0.35 * sc_l.abs()).max(1e-6);
        let det_r = (0.65 * self.fet_fb_r.abs() + 0.35 * sc_r.abs()).max(1e-6);
        let det_linked = det_l.max(det_r);
        let lvl_l = lin_to_db(det_l + link * (det_linked - det_l));
        let lvl_r = lin_to_db(det_r + link * (det_linked - det_r));

        // All-Buttons-In bias: lower threshold, steepened ratio, aggressive sag/pump
        let thr = self.params[1] - if all_buttons { 4.5 } else { 0.0 };
        let ratio = if all_buttons {
            self.params[2].max(14.0)
        } else {
            self.params[2]
        };
        let knee = if all_buttons {
            (self.params[5] * 0.5).max(1.0)
        } else {
            self.params[5]
        };

        let target_gr_l = compute_downward_gr_db(lvl_l, thr, ratio, knee);
        let target_gr_r = compute_downward_gr_db(lvl_r, thr, ratio, knee);

        let atk_ms = if all_buttons {
            (self.params[3] * 0.6).clamp(0.02, 12.0)
        } else {
            self.params[3]
        };
        let base_rel_ms = self.params[4];
        let atk_a = coeff_from_ms(atk_ms, sr);
        let slow_a = coeff_from_ms(320.0, sr);

        self.fet_auto_slow_l = slow_a * self.fet_auto_slow_l + (1.0 - slow_a) * target_gr_l;
        self.fet_auto_slow_r = slow_a * self.fet_auto_slow_r + (1.0 - slow_a) * target_gr_r;

        let rel_ms_l = if auto_rel {
            (base_rel_ms * (0.45 + 0.12 * self.fet_auto_slow_l)).clamp(20.0, 900.0)
        } else if all_buttons {
            (base_rel_ms * 0.72).clamp(20.0, 600.0)
        } else {
            base_rel_ms
        };
        let rel_ms_r = if auto_rel {
            (base_rel_ms * (0.45 + 0.12 * self.fet_auto_slow_r)).clamp(20.0, 900.0)
        } else if all_buttons {
            (base_rel_ms * 0.72).clamp(20.0, 600.0)
        } else {
            base_rel_ms
        };
        let rel_a_l = coeff_from_ms(rel_ms_l, sr);
        let rel_a_r = coeff_from_ms(rel_ms_r, sr);

        let c_l = if target_gr_l > self.fet_gr_l { atk_a } else { rel_a_l };
        let c_r = if target_gr_r > self.fet_gr_r { atk_a } else { rel_a_r };
        self.fet_gr_l = c_l * self.fet_gr_l + (1.0 - c_l) * target_gr_l;
        self.fet_gr_r = c_r * self.fet_gr_r + (1.0 - c_r) * target_gr_r;

        let g_l = db_to_lin(-self.fet_gr_l);
        let g_r = db_to_lin(-self.fet_gr_r);

        let mut y_l = in_l * g_l;
        let mut y_r = in_r * g_r;

        // Transformer + FET ADAA1 odd-harmonic saturation (plus bias grit in All-Buttons mode)
        let sat_drive = 1.0 + drive * 2.4 + if all_buttons { 1.15 } else { 0.0 };
        let bias = if all_buttons { 0.08 } else { 0.0 };
        if sat_drive > 1.02 {
            let norm = 1.0 / sat_drive.tanh();
            y_l = (self.sat_fet_l.process(y_l * sat_drive + bias) - bias.tanh()) * norm;
            y_r = (self.sat_fet_r.process(y_r * sat_drive + bias) - bias.tanh()) * norm;
        }

        self.fet_fb_l = y_l;
        self.fet_fb_r = y_r;

        (y_l, y_r, 0.5 * (self.fet_gr_l + self.fet_gr_r))
    }

    #[inline]
    fn process_opto_stage(
        &mut self,
        in_l: f32,
        in_r: f32,
        sc_l: f32,
        sc_r: f32,
    ) -> (f32, f32, f32) {
        let sr = self.sample_rate;
        let link = self.params[9];
        let peak_red = self.params[7]; // 0..1
        let drive = self.params[10];

        // Optical detector sees sidechain RMS-like level scaled by Peak Reduction
        let det_l = sc_l.abs().max(1e-6);
        let det_r = sc_r.abs().max(1e-6);
        let det_linked = (0.5 * (det_l * det_l + det_r * det_r)).sqrt().max(det_l.max(det_r) * 0.7071);
        let pr_boost_db = peak_red * 28.0;
        let lvl_l = lin_to_db(det_l + link * (det_linked - det_l)) + pr_boost_db;
        let lvl_r = lin_to_db(det_r + link * (det_linked - det_r)) + pr_boost_db;

        // Optical cell has gentle soft-knee (~8..18 dB) and musical 3:1..5:1 ratio
        let thr = self.params[1] + 10.0; // calibrated with peak_red boost
        let ratio = (2.2 + 0.35 * self.params[2]).clamp(1.5, 10.0);
        let knee = (self.params[5] + 6.0).clamp(4.0, 20.0);

        let target_gr_l = compute_downward_gr_db(lvl_l, thr, ratio, knee);
        let target_gr_r = compute_downward_gr_db(lvl_r, thr, ratio, knee);

        // Optical attack (~6..22 ms)
        let opto_atk_ms = (6.0 + 0.5 * self.params[3]).clamp(4.0, 25.0);
        let atk_a = coeff_from_ms(opto_atk_ms, sr);

        // Dual-stage asymmetric program-dependent release:
        // Stage A: Fast initial 50 ms recovery (~50% of GR)
        // Stage B: Slow memory-dependent tail (600 ms .. 2000 ms) remembering prior GR!
        let fast_rel_a = coeff_from_ms(50.0, sr);
        let mem_charge_a = coeff_from_ms(140.0, sr);
        let mem_decay_a = coeff_from_ms(1600.0, sr);

        // Update optical memory cells (tracks sustained GR history in 0..1)
        let mem_in_l = (target_gr_l / 16.0).clamp(0.0, 1.0);
        let mem_in_r = (target_gr_r / 16.0).clamp(0.0, 1.0);
        let mc_l = if mem_in_l > self.opto_mem_l { mem_charge_a } else { mem_decay_a };
        let mc_r = if mem_in_r > self.opto_mem_r { mem_charge_a } else { mem_decay_a };
        self.opto_mem_l = mc_l * self.opto_mem_l + (1.0 - mc_l) * mem_in_l;
        self.opto_mem_r = mc_r * self.opto_mem_r + (1.0 - mc_r) * mem_in_r;

        let slow_rel_ms_l = 600.0 + 1400.0 * self.opto_mem_l;
        let slow_rel_ms_r = 600.0 + 1400.0 * self.opto_mem_r;
        let slow_rel_a_l = coeff_from_ms(slow_rel_ms_l, sr);
        let slow_rel_a_r = coeff_from_ms(slow_rel_ms_r, sr);

        let cf_l = if target_gr_l > self.opto_fast_l { atk_a } else { fast_rel_a };
        let cf_r = if target_gr_r > self.opto_fast_r { atk_a } else { fast_rel_a };
        self.opto_fast_l = cf_l * self.opto_fast_l + (1.0 - cf_l) * target_gr_l;
        self.opto_fast_r = cf_r * self.opto_fast_r + (1.0 - cf_r) * target_gr_r;

        let cs_l = if target_gr_l > self.opto_slow_l { atk_a } else { slow_rel_a_l };
        let cs_r = if target_gr_r > self.opto_slow_r { atk_a } else { slow_rel_a_r };
        self.opto_slow_l = cs_l * self.opto_slow_l + (1.0 - cs_l) * target_gr_l;
        self.opto_slow_r = cs_r * self.opto_slow_r + (1.0 - cs_r) * target_gr_r;

        let gr_l = 0.52 * self.opto_fast_l + 0.48 * self.opto_slow_l;
        let gr_r = 0.52 * self.opto_fast_r + 0.48 * self.opto_slow_r;

        let mut y_l = in_l * db_to_lin(-gr_l);
        let mut y_r = in_r * db_to_lin(-gr_r);

        // Warm triode tube makeup saturation (even + odd harmonics)
        let tube_drive = 1.0 + drive * 1.65;
        if tube_drive > 1.01 {
            let bias = 0.06 * drive;
            let norm = 1.0 / tube_drive.tanh();
            y_l = (self.sat_tube_l.process(y_l * tube_drive + bias) - bias.tanh()) * norm;
            y_r = (self.sat_tube_r.process(y_r * tube_drive + bias) - bias.tanh()) * norm;
        }

        (y_l, y_r, 0.5 * (gr_l + gr_r))
    }

    #[inline]
    fn process_vca_bus(
        &mut self,
        in_l: f32,
        in_r: f32,
        sc_l: f32,
        sc_r: f32,
    ) -> (f32, f32, f32) {
        let sr = self.sample_rate;
        let link = self.params[9];
        let auto_rel = self.params[12] >= 0.5;
        let drive = self.params[10];

        let det_l = sc_l.abs().max(1e-6);
        let det_r = sc_r.abs().max(1e-6);
        let det_linked = det_l.max(det_r);
        let lvl_l = lin_to_db(det_l + link * (det_linked - det_l));
        let lvl_r = lin_to_db(det_r + link * (det_linked - det_r));

        let target_gr_l = compute_downward_gr_db(lvl_l, self.params[1], self.params[2], self.params[5]);
        let target_gr_r = compute_downward_gr_db(lvl_r, self.params[1], self.params[2], self.params[5]);

        let atk_a = coeff_from_ms(self.params[3], sr);
        let slow_a = coeff_from_ms(400.0, sr);
        self.vca_slow_l = slow_a * self.vca_slow_l + (1.0 - slow_a) * target_gr_l;
        self.vca_slow_r = slow_a * self.vca_slow_r + (1.0 - slow_a) * target_gr_r;

        let rel_ms_l = if auto_rel {
            (self.params[4] * (0.4 + 0.14 * self.vca_slow_l)).clamp(25.0, 1000.0)
        } else {
            self.params[4]
        };
        let rel_ms_r = if auto_rel {
            (self.params[4] * (0.4 + 0.14 * self.vca_slow_r)).clamp(25.0, 1000.0)
        } else {
            self.params[4]
        };
        let rel_a_l = coeff_from_ms(rel_ms_l, sr);
        let rel_a_r = coeff_from_ms(rel_ms_r, sr);

        let c_l = if target_gr_l > self.vca_gr_l { atk_a } else { rel_a_l };
        let c_r = if target_gr_r > self.vca_gr_r { atk_a } else { rel_a_r };
        self.vca_gr_l = c_l * self.vca_gr_l + (1.0 - c_l) * target_gr_l;
        self.vca_gr_r = c_r * self.vca_gr_r + (1.0 - c_r) * target_gr_r;

        let mut y_l = in_l * db_to_lin(-self.vca_gr_l);
        let mut y_r = in_r * db_to_lin(-self.vca_gr_r);

        let bus_drive = 1.0 + drive * 1.1;
        if bus_drive > 1.01 {
            let norm = 1.0 / bus_drive.tanh();
            y_l = self.sat_fet_l.process(y_l * bus_drive) * norm;
            y_r = self.sat_fet_r.process(y_r * bus_drive) * norm;
        }

        (y_l, y_r, 0.5 * (self.vca_gr_l + self.vca_gr_r))
    }

    #[inline]
    fn process_upward_reverse(
        &mut self,
        in_l: f32,
        in_r: f32,
        sc_l: f32,
        sc_r: f32,
    ) -> (f32, f32, f32) {
        let sr = self.sample_rate;
        let link = self.params[9];
        let drive = self.params[10];

        // Smooth level envelope in linear domain
        let det_l = sc_l.abs();
        let det_r = sc_r.abs();
        let det_linked = det_l.max(det_r);
        let in_env_l = det_l + link * (det_linked - det_l);
        let in_env_r = det_r + link * (det_linked - det_r);

        let atk_a = coeff_from_ms(self.params[3].max(0.5), sr);
        let rel_a = coeff_from_ms(self.params[4], sr);

        let c_l = if in_env_l > self.up_env_l { atk_a } else { rel_a };
        let c_r = if in_env_r > self.up_env_r { atk_a } else { rel_a };
        self.up_env_l = c_l * self.up_env_l + (1.0 - c_l) * in_env_l;
        self.up_env_r = c_r * self.up_env_r + (1.0 - c_r) * in_env_r;

        let lvl_db_l = lin_to_db(self.up_env_l);
        let lvl_db_r = lin_to_db(self.up_env_r);

        let boost_l = compute_upward_boost_db(lvl_db_l, self.params[1], self.params[2], self.params[5]);
        let boost_r = compute_upward_boost_db(lvl_db_r, self.params[1], self.params[2], self.params[5]);

        let mut y_l = in_l * db_to_lin(boost_l);
        let mut y_r = in_r * db_to_lin(boost_r);

        let warm_drive = 1.0 + drive * 1.2;
        if warm_drive > 1.01 {
            let norm = 1.0 / warm_drive.tanh();
            y_l = self.sat_tube_l.process(y_l * warm_drive) * norm;
            y_r = self.sat_tube_r.process(y_r * warm_drive) * norm;
        }

        // Negative GR indicates upward boost
        (y_l, y_r, -0.5 * (boost_l + boost_r))
    }
}

impl SympEffect for SympDynamics {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.dynamics"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Dynamics"
    }

    fn category(&self) -> &'static str {
        "Dynamics"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &DYNAMICS_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < DYNAMICS_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < DYNAMICS_PARAM_COUNT && value.is_finite() {
            self.params[idx] = DYNAMICS_PARAM_SPECS[idx].clamp(value);
        }
    }

    fn preset_count(&self) -> usize {
        DYNAMICS_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(DYNAMICS_PRESET_COUNT - 1);
        let p = &DYNAMICS_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(DYNAMICS_PRESET_COUNT - 1);
        let p = &DYNAMICS_PRESETS[idx];
        let mut i = 0;
        while i < DYNAMICS_PARAM_COUNT {
            self.params[i] = DYNAMICS_PARAM_SPECS[i].clamp(p.params[i]);
            i += 1;
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.clamp(8000.0, 384_000.0);
        self.dc_l.set_sample_rate(self.sample_rate);
        self.dc_r.set_sample_rate(self.sample_rate);
    }

    fn reset(&mut self) {
        self.sc_hpf_l.clear();
        self.sc_hpf_r.clear();
        self.fet_fb_l = 0.0;
        self.fet_fb_r = 0.0;
        self.fet_gr_l = 0.0;
        self.fet_gr_r = 0.0;
        self.fet_auto_slow_l = 0.0;
        self.fet_auto_slow_r = 0.0;
        self.opto_fast_l = 0.0;
        self.opto_fast_r = 0.0;
        self.opto_slow_l = 0.0;
        self.opto_slow_r = 0.0;
        self.opto_mem_l = 0.0;
        self.opto_mem_r = 0.0;
        self.vca_gr_l = 0.0;
        self.vca_gr_r = 0.0;
        self.vca_slow_l = 0.0;
        self.vca_slow_r = 0.0;
        self.up_env_l = 0.0;
        self.up_env_r = 0.0;
        self.sat_fet_l.clear();
        self.sat_fet_r.clear();
        self.sat_tube_l.clear();
        self.sat_tube_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.last_gr_db = 0.0;
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let len = l.len().min(r.len());
        let mode = self.mode();
        let sc_hz = self.params[8];
        let makeup = db_to_lin(self.params[11]);
        let mix = self.params[13];
        let ceiling_on = self.params[14] >= 0.5;
        let out_gain = self.params[15];
        let sr = self.sample_rate;

        for i in 0..len {
            let dry_l = if l[i].is_finite() { l[i] } else { 0.0 };
            let dry_r = if r[i].is_finite() { r[i] } else { 0.0 };

            let sc_l = self.sc_hpf_l.process(dry_l, sc_hz, sr);
            let sc_r = self.sc_hpf_r.process(dry_r, sc_hz, sr);

            let (wet_l, wet_r, gr_db) = match mode {
                DynamicsMode::FetFast => self.process_fet_stage(dry_l, dry_r, sc_l, sc_r),
                DynamicsMode::OptoSmooth => self.process_opto_stage(dry_l, dry_r, sc_l, sc_r),
                DynamicsMode::FetIntoOpto => {
                    let (mid_l, mid_r, gr1) = self.process_fet_stage(dry_l, dry_r, sc_l, sc_r);
                    let (out_l, out_r, gr2) = self.process_opto_stage(mid_l, mid_r, mid_l, mid_r);
                    (out_l, out_r, gr1 + gr2)
                }
                DynamicsMode::VcaBusGlue => self.process_vca_bus(dry_l, dry_r, sc_l, sc_r),
                DynamicsMode::UpwardReverse => self.process_upward_reverse(dry_l, dry_r, sc_l, sc_r),
            };
            self.last_gr_db = gr_db;

            // DC block after nonlinear saturation, apply makeup & parallel blend
            let clean_l = self.dc_l.process(wet_l) * makeup;
            let clean_r = self.dc_r.process(wet_r) * makeup;

            let blend_l = (dry_l + mix * (clean_l - dry_l)) * out_gain;
            let blend_r = (dry_r + mix * (clean_r - dry_r)) * out_gain;

            l[i] = ceiling_limit(blend_l, ceiling_on);
            r[i] = ceiling_limit(blend_r, ceiling_on);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{string::String, vec::Vec, vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "fabfilter",
        "volcano",
        "pro-q",
        "pro-c",
        "soundtoys",
        "filterfreak",
        "polyverse",
        "filterverse",
        "arturia",
        "ms-20",
        "moog",
        "uad",
        "1176",
        "la-2a",
        "teletronix",
        "ssl",
        "cytomic",
        "kotelnikov",
        "mutron",
        "korg",
    ];

    fn make_test_signal(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr;
            let env = if (i % 4800) < 600 { 0.85 } else { 0.12 };
            l[i] = env * (TAU * 220.0 * t).sin() + 0.15 * env * (TAU * 660.0 * t).sin();
            r[i] = env * (TAU * 221.5 * t).sin() + 0.15 * env * (TAU * 664.0 * t).sin();
        }
        (l, r)
    }

    #[test]
    fn params_round_trip_and_clamp() {
        let mut fx = SympDynamics::new(48_000.0);
        let specs = fx.param_specs();
        assert_eq!(specs.len(), 16);
        for spec in specs {
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                spec.min + 0.37 * (spec.max - spec.min)
            };
            fx.set_param(spec.id, mid);
            assert!(
                (fx.get_param(spec.id) - mid).abs() < 1e-5,
                "param {} round-trip mismatch",
                spec.name
            );
            fx.set_param(spec.id, spec.min - 100.0);
            assert!((fx.get_param(spec.id) - spec.min).abs() < 1e-5);
            fx.set_param(spec.id, spec.max + 100.0);
            assert!((fx.get_param(spec.id) - spec.max).abs() < 1e-5);
        }
    }

    #[test]
    fn all_presets_render_finite_bounded_audio() {
        let mut fx = SympDynamics::new(48_000.0);
        assert_eq!(fx.preset_count(), 12);
        for p in 0..fx.preset_count() {
            fx.load_preset(p);
            fx.reset();
            let (mut l, mut r) = make_test_signal(4096, 48_000.0);
            fx.process_stereo(&mut l, &mut r);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr.is_finite(), "non-finite in preset {p}");
                peak = peak.max(sl.abs()).max(sr.abs());
                energy += sl * sl + sr * sr;
            }
            assert!(peak <= 1.0 + 1e-6, "preset {p} exceeded peak 1.0: {peak}");
            assert!(energy > 1e-3, "preset {p} produced silence");
        }
    }

    #[test]
    fn fet_fast_reduces_transient_peak() {
        let mut fx = SympDynamics::new(48_000.0);
        fx.set_param(0, DynamicsMode::FetFast.as_f32());
        fx.set_param(1, -24.0); // Threshold
        fx.set_param(2, 12.0);  // Ratio
        fx.set_param(3, 0.05);  // Ultra-fast attack
        fx.set_param(4, 80.0);  // Release
        fx.set_param(10, 0.2);  // Mild drive
        fx.set_param(11, 0.0);  // 0 dB makeup
        fx.set_param(13, 1.0);  // 100% wet
        fx.set_param(15, 1.0);  // Unity output
        fx.reset();

        // Loud 0.90 transient burst
        let mut l = vec![0.0_f32; 2048];
        let mut r = vec![0.0_f32; 2048];
        for i in 0..2048 {
            let s = 0.90 * (TAU * 440.0 * i as f32 / 48_000.0).sin();
            l[i] = s;
            r[i] = s;
        }
        let in_peak = l.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        fx.process_stereo(&mut l, &mut r);
        let steady_peak = l[256..].iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        assert!(
            steady_peak < in_peak * 0.55,
            "FetFast did not reduce transient peak enough: in={in_peak}, out={steady_peak}"
        );
        assert!(fx.gain_reduction_db() > 6.0);
    }

    #[test]
    fn upward_reverse_boosts_low_level_tails_and_preserves_peaks() {
        let mut fx = SympDynamics::new(48_000.0);
        fx.set_param(0, DynamicsMode::UpwardReverse.as_f32());
        fx.set_param(1, -12.0); // Threshold
        fx.set_param(2, 5.0);   // Ratio
        fx.set_param(3, 1.0);   // Fast attack
        fx.set_param(4, 60.0);  // Release
        fx.set_param(5, 2.0);   // Tight knee
        fx.set_param(10, 0.0);  // Clean
        fx.set_param(11, 0.0);  // 0 dB makeup
        fx.set_param(13, 1.0);  // 100% wet
        fx.set_param(14, 0.0);  // Ceiling off for clean gain check
        fx.set_param(15, 1.0);
        fx.reset();

        // Quiet tail (~-32 dB = 0.025 linear)
        let mut l_quiet = vec![0.0_f32; 4096];
        let mut r_quiet = vec![0.0_f32; 4096];
        for i in 0..4096 {
            let s = 0.025 * (TAU * 330.0 * i as f32 / 48_000.0).sin();
            l_quiet[i] = s;
            r_quiet[i] = s;
        }
        let in_rms = (l_quiet[2048..].iter().map(|x| x * x).sum::<f32>() / 2048.0).sqrt();
        fx.process_stereo(&mut l_quiet, &mut r_quiet);
        let out_rms = (l_quiet[2048..].iter().map(|x| x * x).sum::<f32>() / 2048.0).sqrt();
        assert!(
            out_rms > in_rms * 2.0,
            "UpwardReverse should boost quiet tail: in_rms={in_rms}, out_rms={out_rms}"
        );

        // Loud peak (~-3 dB = 0.70 linear, well above -12 dB threshold) stays untouched
        fx.reset();
        let mut l_loud = vec![0.0_f32; 4096];
        let mut r_loud = vec![0.0_f32; 4096];
        for i in 0..4096 {
            let s = 0.70 * (TAU * 330.0 * i as f32 / 48_000.0).sin();
            l_loud[i] = s;
            r_loud[i] = s;
        }
        let loud_in_rms = (l_loud[2048..].iter().map(|x| x * x).sum::<f32>() / 2048.0).sqrt();
        fx.process_stereo(&mut l_loud, &mut r_loud);
        let loud_out_rms = (l_loud[2048..].iter().map(|x| x * x).sum::<f32>() / 2048.0).sqrt();
        assert!(
            (loud_out_rms - loud_in_rms).abs() / loud_in_rms < 0.08,
            "UpwardReverse should leave peaks untouched: in={loud_in_rms}, out={loud_out_rms}"
        );
    }

    #[test]
    fn bit_determinism_across_reset() {
        let mut fx = SympDynamics::new(48_000.0);
        fx.load_preset(2); // All-Buttons Room Crush
        let (mut l1, mut r1) = make_test_signal(2048, 48_000.0);
        let (mut l2, mut r2) = (l1.clone(), r1.clone());

        fx.reset();
        fx.process_stereo(&mut l1, &mut r1);
        fx.reset();
        fx.process_stereo(&mut l2, &mut r2);

        for i in 0..2048 {
            assert_eq!(l1[i].to_bits(), l2[i].to_bits(), "L mismatch at {i}");
            assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "R mismatch at {i}");
        }
    }

    #[test]
    fn sample_rate_invariance_48k_vs_96k() {
        let dur_s = 0.25_f32;
        let n48 = (48_000.0 * dur_s) as usize;
        let n96 = (96_000.0 * dur_s) as usize;

        let mut fx48 = SympDynamics::new(48_000.0);
        let mut fx96 = SympDynamics::new(96_000.0);
        fx48.load_preset(3); // Silky Optical Leveler
        fx96.load_preset(3);

        let (mut l48, mut r48) = make_test_signal(n48, 48_000.0);
        let (mut l96, mut r96) = make_test_signal(n96, 96_000.0);

        fx48.process_stereo(&mut l48, &mut r48);
        fx96.process_stereo(&mut l96, &mut r96);

        let rms48 = (l48[n48 / 2..].iter().map(|x| x * x).sum::<f32>() / (n48 / 2) as f32).sqrt();
        let rms96 = (l96[n96 / 2..].iter().map(|x| x * x).sum::<f32>() / (n96 / 2) as f32).sqrt();
        let diff_db = (20.0_f32 * (rms48 / rms96.max(1e-6)).log10()).abs();
        assert!(
            diff_db < 0.75,
            "48k vs 96k RMS diverged by {diff_db:.3} dB (rms48={rms48}, rms96={rms96})"
        );
    }

    #[test]
    fn zero_third_party_trademarks() {
        let fx = SympDynamics::new(48_000.0);
        let mut texts: Vec<String> = vec![
            fx.effect_id().to_lowercase(),
            fx.display_name().to_lowercase(),
            fx.category().to_lowercase(),
        ];
        for spec in fx.param_specs() {
            texts.push(spec.name.to_lowercase());
            texts.push(spec.group.to_lowercase());
            texts.push(spec.unit.to_lowercase());
        }
        for i in 0..fx.preset_count() {
            let meta = fx.preset_meta(i);
            texts.push(meta.name.to_lowercase());
            texts.push(meta.category.to_lowercase());
            texts.push(meta.author.to_lowercase());
        }
        for text in &texts {
            for &tm in FORBIDDEN_TRADEMARKS {
                assert!(
                    !text.contains(tm),
                    "forbidden trademark '{tm}' found in '{text}'"
                );
            }
        }
    }
}
