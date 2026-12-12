//! SYMP FilterLab — 4-Slot Multi-Topology Resonant Filter & Modulator (`fx_filter.rs`).
//!
//! Clean-room, zero-external-dependency, zero-allocation stereo creative filter studio
//! implementing `symp_model::SympEffect`:
//!
//! - **4 Independent Resonant Filter Slots** with per-slot pan, level, and cutoff offset,
//!   routable in 4 topologies (`FilterRouting`: `Serial`, `Parallel`, `LeftRightSplit`,
//!   `MidSideSplit`).
//! - **9 Filter Topologies (`FilterLabType`)**:
//!   - `ZdfLp12`, `ZdfLp24`, `ZdfBp12`, `ZdfHp12`, `ZdfNotch` (TPT Zero-Delay-Feedback SVF)
//!   - `DiodeScream` (nonlinear asymmetric diode clipping inside the resonance feedback loop
//!     for organic, strictly bounded self-oscillation)
//!   - `Ladder24Warm` (4-pole saturating transistor ladder with bass compensation)
//!   - `VowelFormant` (smooth `A-E-I-O-U` parallel 3-formant vocal morpher)
//!   - `CombResonator` (pitched stereo fractional-delay comb resonator)
//! - **Built-In Creative Modulation**:
//!   - Envelope Follower (positive OR **Reverse Sweep**)
//!   - Quadrature Stereo LFO (`0..180°` L/R phase offset)
//!   - **16-Step Rhythmic Filter Sequencer** with 8 musical step patterns
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies, strict 0 heap allocations in `process_stereo()`, `set_param()`,
//!   `load_preset()`, `reset()`, `set_sample_rate()`.
//! - Exact sample-rate-invariant time constants across 44.1..192 kHz.
//! - Bit-deterministic, finite, bounded output (`|out| <= 1.0`) even at max resonance/drive.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{LN_2, PI, TAU};
use symp_model::{ParamSpec, PresetMeta, SympEffect};

pub const FILTERLAB_SLOTS: usize = 4;
pub const FILTERLAB_PARAM_COUNT: usize = 20;
pub const FILTERLAB_PRESET_COUNT: usize = 12;

const COMB_BUF_LEN: usize = 2048;
const COMB_BUF_MASK: usize = COMB_BUF_LEN - 1;

/// Routing topology for the 4 independent filter slots.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FilterRouting {
    /// Cascaded multi-stage resonant filtering.
    Serial = 0,
    /// All 4 slots run in parallel with independent pan, level, and harmonic offset.
    Parallel = 1,
    /// Slots 0 & 2 process Left; Slots 1 & 3 process Right with stereo spread.
    LeftRightSplit = 2,
    /// Slots 0 & 2 sculpt Mid; Slots 1 & 3 sculpt Side with Mid/Side balance.
    MidSideSplit = 3,
}

impl FilterRouting {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Serial,
            1 => Self::Parallel,
            2 => Self::LeftRightSplit,
            _ => Self::MidSideSplit,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Filter algorithm selectable per `SympFilterLab` instance.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FilterLabType {
    ZdfLp12 = 0,
    ZdfLp24 = 1,
    ZdfBp12 = 2,
    ZdfHp12 = 3,
    ZdfNotch = 4,
    /// Nonlinear diode clipping inside the resonance feedback loop.
    DiodeScream = 5,
    /// 4-pole saturating transistor ladder.
    Ladder24Warm = 6,
    /// Smooth A-E-I-O-U parallel 3-formant resonant vowel morpher.
    VowelFormant = 7,
    /// Pitched stereo comb resonator.
    CombResonator = 8,
}

impl FilterLabType {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::ZdfLp12,
            1 => Self::ZdfLp24,
            2 => Self::ZdfBp12,
            3 => Self::ZdfHp12,
            4 => Self::ZdfNotch,
            5 => Self::DiodeScream,
            6 => Self::Ladder24Warm,
            7 => Self::VowelFormant,
            _ => Self::CombResonator,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }
}

/// Complete 20-parameter control surface for `SympFilterLab`.
pub const FILTERLAB_PARAM_SPECS: [ParamSpec; FILTERLAB_PARAM_COUNT] = [
    ParamSpec::new(0, "Routing", "Routing", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Filter Type", "Filter", 0.0, 8.0, 1.0, "", true),
    ParamSpec::new(2, "Cutoff Hz", "Filter", 20.0, 18_000.0, 1800.0, "Hz", false),
    ParamSpec::new(3, "Resonance", "Filter", 0.0, 1.0, 0.35, "%", false),
    ParamSpec::new(4, "Drive / Diode Grit", "Filter", 0.0, 1.0, 0.20, "%", false),
    ParamSpec::new(5, "Formant Morph", "Filter", 0.0, 1.0, 0.25, "%", false),
    ParamSpec::new(6, "Stereo Spread", "Routing", 0.0, 1.0, 0.25, "%", false),
    ParamSpec::new(7, "LFO Rate Hz", "LFO", 0.05, 20.0, 1.2, "Hz", false),
    ParamSpec::new(8, "LFO Depth", "LFO", 0.0, 1.0, 0.0, "%", false),
    ParamSpec::new(9, "LFO Stereo Phase", "LFO", 0.0, 180.0, 90.0, "deg", false),
    ParamSpec::new(10, "Env Follow Amt", "Envelope", 0.0, 1.0, 0.0, "%", false),
    ParamSpec::new(11, "Reverse Env Sweep", "Envelope", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(12, "Step Seq Enable", "Sequencer", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(13, "Step Rate Hz", "Sequencer", 0.5, 24.0, 4.0, "Hz", false),
    ParamSpec::new(14, "Step Pattern", "Sequencer", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(15, "Slot 2 Offset", "Routing", -24.0, 24.0, 7.0, "st", false),
    ParamSpec::new(16, "Mid/Side Balance", "Routing", 0.0, 1.0, 0.50, "%", false),
    ParamSpec::new(17, "Dry/Wet Mix", "Output", 0.0, 1.0, 1.0, "%", false),
    ParamSpec::new(18, "Warmth", "Output", 0.0, 1.0, 0.20, "%", false),
    ParamSpec::new(19, "Output Gain", "Output", 0.0, 1.5, 1.0, "x", false),
];

/// Factory preset descriptor for `SympFilterLab`.
#[derive(Debug, Clone, Copy)]
pub struct FilterLabPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub params: [f32; FILTERLAB_PARAM_COUNT],
}

/// 12 trademark-free factory presets covering all topologies, routings, and modulators.
pub const FILTERLAB_PRESETS: [FilterLabPreset; FILTERLAB_PRESET_COUNT] = [
    FilterLabPreset {
        name: "Warm Ladder Sweep",
        category: "Analog",
        author: "SYMP Studio",
        // Rout, Type, Cut, Res, Drv, Frm, Spr, LfoR, LfoD, LfoP, EnvA, RevE, SeqE, SeqR, SeqP, S2O, MS, Mix, Wrm, Out
        params: [0.0, 6.0, 1100.0, 0.42, 0.28, 0.2, 0.30, 0.45, 0.48, 90.0, 0.15, 0.0, 0.0, 4.0, 0.0, 5.0, 0.5, 1.0, 0.42, 1.0],
    },
    FilterLabPreset {
        name: "Acid Diode Screamer",
        category: "Aggressive",
        author: "SYMP Studio",
        params: [0.0, 5.0, 680.0, 0.88, 0.78, 0.0, 0.22, 1.8, 0.22, 60.0, 0.35, 0.0, 1.0, 8.0, 0.0, 7.0, 0.5, 1.0, 0.55, 0.95],
    },
    FilterLabPreset {
        name: "Funky Envelope Wah",
        category: "Funk",
        author: "SYMP Studio",
        params: [1.0, 2.0, 420.0, 0.65, 0.32, 0.2, 0.35, 0.8, 0.08, 90.0, 0.82, 0.0, 0.0, 4.0, 2.0, 12.0, 0.5, 0.92, 0.30, 1.05],
    },
    FilterLabPreset {
        name: "Reverse Ducking Filter",
        category: "Creative",
        author: "SYMP Studio",
        params: [0.0, 1.0, 4200.0, 0.52, 0.22, 0.0, 0.25, 0.35, 0.15, 90.0, 0.85, 1.0, 0.0, 4.0, 0.0, -5.0, 0.5, 1.0, 0.28, 1.0],
    },
    FilterLabPreset {
        name: "Vowel Choir Morpher",
        category: "Formant",
        author: "SYMP Studio",
        params: [1.0, 7.0, 1000.0, 0.58, 0.18, 0.35, 0.55, 0.65, 0.68, 90.0, 0.20, 0.0, 0.0, 4.0, 4.0, 4.0, 0.5, 0.90, 0.35, 1.05],
    },
    FilterLabPreset {
        name: "Rhythmic 16-Step Trance",
        category: "Rhythmic",
        author: "SYMP Studio",
        params: [2.0, 1.0, 750.0, 0.55, 0.30, 0.0, 0.65, 0.5, 0.12, 120.0, 0.10, 0.0, 1.0, 8.0, 1.0, 7.0, 0.5, 1.0, 0.25, 1.0],
    },
    FilterLabPreset {
        name: "Psychedelic Notch Swirl",
        category: "Modulation",
        author: "SYMP Studio",
        params: [2.0, 4.0, 1400.0, 0.72, 0.20, 0.0, 0.80, 0.95, 0.75, 180.0, 0.15, 0.0, 0.0, 4.0, 4.0, 9.0, 0.5, 0.88, 0.22, 1.0],
    },
    FilterLabPreset {
        name: "Metallic Comb Shimmer",
        category: "Resonator",
        author: "SYMP Studio",
        params: [1.0, 8.0, 330.0, 0.78, 0.24, 0.0, 0.75, 0.35, 0.28, 90.0, 0.12, 0.0, 0.0, 4.0, 6.0, 7.0, 0.5, 0.72, 0.30, 1.0],
    },
    FilterLabPreset {
        name: "Mid-Side Air Sculptor",
        category: "Mastering",
        author: "SYMP Studio",
        params: [3.0, 3.0, 260.0, 0.18, 0.08, 0.0, 0.30, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 12.0, 0.62, 0.85, 0.15, 1.0],
    },
    FilterLabPreset {
        name: "Dub Sub Lowpass",
        category: "Dub",
        author: "SYMP Studio",
        params: [0.0, 0.0, 520.0, 0.64, 0.45, 0.0, 0.20, 0.28, 0.38, 90.0, 0.25, 0.0, 0.0, 3.0, 5.0, -7.0, 0.5, 1.0, 0.50, 1.0],
    },
    FilterLabPreset {
        name: "Dual Band Formant Talk",
        category: "Formant",
        author: "SYMP Studio",
        params: [0.0, 7.0, 1150.0, 0.62, 0.26, 0.15, 0.40, 1.1, 0.22, 90.0, 0.75, 0.0, 0.0, 6.0, 2.0, 5.0, 0.5, 0.92, 0.32, 1.05],
    },
    FilterLabPreset {
        name: "Stereo Acid Stepper",
        category: "Rhythmic",
        author: "SYMP Studio",
        params: [2.0, 5.0, 540.0, 0.82, 0.68, 0.0, 0.78, 0.7, 0.25, 135.0, 0.22, 0.0, 1.0, 10.0, 6.0, 12.0, 0.5, 0.95, 0.45, 0.95],
    },
];

/// 8 musical 16-step sequencer patterns (values in `-1.0..=1.0` octave offset units).
const STEP_PATTERNS: [[f32; 16]; 8] = [
    // 0: Rising Acid
    [-0.8, -0.5, -0.2, 0.1, -0.6, 0.3, 0.0, 0.6, -0.4, 0.2, 0.5, 0.8, 0.1, 0.6, 0.9, 1.0],
    // 1: Falling Trance
    [1.0, 0.6, 0.2, -0.2, 0.8, 0.4, 0.0, -0.4, 0.6, 0.2, -0.2, -0.6, 0.4, 0.0, -0.5, -0.9],
    // 2: Funky Syncopated
    [0.9, -0.7, 0.4, -0.6, -0.8, 0.8, -0.4, 0.3, 0.7, -0.8, 0.5, 0.9, -0.7, 0.2, -0.5, 0.6],
    // 3: Triplet Pulse
    [0.85, -0.4, -0.7, 0.85, -0.4, -0.7, 0.85, -0.4, -0.7, 0.85, -0.4, -0.7, 0.6, 0.2, -0.3, -0.8],
    // 4: Psychedelic Wave
    [0.0, 0.4, 0.75, 0.95, 1.0, 0.75, 0.35, -0.1, -0.5, -0.8, -1.0, -0.85, -0.5, -0.1, 0.3, 0.6],
    // 5: Staccato Gate
    [1.0, -1.0, 1.0, -1.0, 0.5, -1.0, 0.9, -1.0, 1.0, -1.0, 0.4, -1.0, 0.8, -0.8, 0.6, -1.0],
    // 6: Euclidean Groove
    [0.9, -0.6, -0.6, 0.7, -0.6, -0.6, 0.8, -0.6, 0.6, -0.6, -0.6, 0.9, -0.6, 0.5, -0.6, -0.8],
    // 7: S&H Scatter
    [0.7, -0.9, 0.2, 0.95, -0.4, 0.5, -0.85, 0.1, 0.8, -0.3, -0.7, 0.6, 0.9, -0.95, 0.35, -0.2],
];

/// Vocal formant table for A, E, I, O, U: `[F1_hz, F2_hz, F3_hz]`.
const VOWEL_FORMANTS: [[f32; 3]; 5] = [
    [730.0, 1090.0, 2440.0], // A
    [530.0, 1840.0, 2480.0], // E
    [270.0, 2290.0, 3010.0], // I
    [570.0, 840.0, 2410.0],  // O
    [300.0, 870.0, 2240.0],  // U
];

// ---------------------------------------------------------------------------
// Internal zero-alloc DSP helpers
// ---------------------------------------------------------------------------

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

/// Unconditionally stable TPT Zero-Delay-Feedback SVF (single or cascaded 2-stage).
#[derive(Debug, Clone, Copy)]
struct TptSvf {
    ic1_a: f32,
    ic2_a: f32,
    ic1_b: f32,
    ic2_b: f32,
}

impl TptSvf {
    const fn new() -> Self {
        Self {
            ic1_a: 0.0,
            ic2_a: 0.0,
            ic1_b: 0.0,
            ic2_b: 0.0,
        }
    }

    fn clear(&mut self) {
        self.ic1_a = 0.0;
        self.ic2_a = 0.0;
        self.ic1_b = 0.0;
        self.ic2_b = 0.0;
    }

    #[inline]
    fn stage(v0: f32, g: f32, k: f32, ic1: &mut f32, ic2: &mut f32) -> (f32, f32, f32) {
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - *ic2;
        let v1 = a1 * *ic1 + a2 * v3;
        let v2 = *ic2 + a2 * *ic1 + a3 * v3;
        *ic1 = 2.0 * v1 - *ic1;
        *ic2 = 2.0 * v2 - *ic2;
        let hp = v0 - k * v1 - v2;
        (v2, v1, hp)
    }

    #[inline]
    fn process_lp12(&mut self, x: f32, fc: f32, q: f32, sr: f32) -> f32 {
        let g = (PI * fc.clamp(20.0, sr * 0.44) / sr).tan();
        let k = 1.0 / q.clamp(0.5, 16.0);
        Self::stage(x, g, k, &mut self.ic1_a, &mut self.ic2_a).0
    }

    #[inline]
    fn process_lp24(&mut self, x: f32, fc: f32, q: f32, sr: f32) -> f32 {
        let g = (PI * fc.clamp(20.0, sr * 0.44) / sr).tan();
        let qc = q.clamp(0.5, 16.0);
        let k1 = 1.0 / qc;
        let k2 = 1.0 / (0.7071 + 0.18 * (qc - 0.7071).max(0.0));
        let (lp1, _, _) = Self::stage(x, g, k1, &mut self.ic1_a, &mut self.ic2_a);
        Self::stage(lp1, g, k2, &mut self.ic1_b, &mut self.ic2_b).0
    }

    #[inline]
    fn process_bp12(&mut self, x: f32, fc: f32, q: f32, sr: f32) -> f32 {
        let g = (PI * fc.clamp(20.0, sr * 0.44) / sr).tan();
        let k = 1.0 / q.clamp(0.5, 16.0);
        let (_, bp, _) = Self::stage(x, g, k, &mut self.ic1_a, &mut self.ic2_a);
        bp * k
    }

    #[inline]
    fn process_hp12(&mut self, x: f32, fc: f32, q: f32, sr: f32) -> f32 {
        let g = (PI * fc.clamp(20.0, sr * 0.44) / sr).tan();
        let k = 1.0 / q.clamp(0.5, 16.0);
        Self::stage(x, g, k, &mut self.ic1_a, &mut self.ic2_a).2
    }

    #[inline]
    fn process_notch(&mut self, x: f32, fc: f32, q: f32, sr: f32) -> f32 {
        let g = (PI * fc.clamp(20.0, sr * 0.44) / sr).tan();
        let k = 1.0 / q.clamp(0.5, 16.0);
        let (lp, _, hp) = Self::stage(x, g, k, &mut self.ic1_a, &mut self.ic2_a);
        lp + hp
    }
}

/// Nonlinear diode-feedback Sallen-Key resonator.
/// Asymmetric diode clipping inside the resonance feedback path yields organic,
/// strictly bounded screaming self-oscillation at high resonance & drive.
#[derive(Debug, Clone, Copy)]
struct DiodeScreamCore {
    s1: f32,
    s2: f32,
}

impl DiodeScreamCore {
    const fn new() -> Self {
        Self { s1: 0.0, s2: 0.0 }
    }

    fn clear(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    #[inline]
    fn diode_clip(u: f32) -> f32 {
        // Asymmetric soft diode conduction curve, strictly bounded in (-0.95, 0.95)
        let asym = u + 0.14 * u * u / (1.0 + u.abs());
        asym.tanh() * 0.94
    }

    #[inline]
    fn process(&mut self, x: f32, fc: f32, res: f32, drive: f32, sr: f32) -> f32 {
        let fc_c = fc.clamp(25.0, sr * 0.42);
        let g = (PI * fc_c / sr).tan().clamp(0.0005, 5.0);
        let big_g = g / (1.0 + g);

        // Input saturation + nonlinear diode clipping inside resonance feedback loop
        let pre = (x * (1.0 + 2.2 * drive)).tanh();
        let k_res = res.clamp(0.0, 1.0) * (2.15 + 1.15 * drive);
        let bp_fb = self.s1 - self.s2;
        let diode_fb = Self::diode_clip(k_res * bp_fb);

        let u0 = pre + diode_fb;

        // Two cascaded TPT 1-pole integrators
        let v1 = (u0 - self.s1) * big_g;
        let y1 = v1 + self.s1;
        self.s1 = (y1 + v1).clamp(-4.0, 4.0);

        let v2 = (y1 - self.s2) * big_g;
        let y2 = v2 + self.s2;
        self.s2 = (y2 + v2).clamp(-4.0, 4.0);

        (y2 * 0.85).tanh()
    }
}

/// 4-pole saturating transistor ladder with bass-loss compensation.
#[derive(Debug, Clone, Copy)]
struct Ladder24Core {
    s: [f32; 4],
}

impl Ladder24Core {
    const fn new() -> Self {
        Self { s: [0.0; 4] }
    }

    fn clear(&mut self) {
        self.s = [0.0; 4];
    }

    #[inline]
    fn process(&mut self, x: f32, fc: f32, res: f32, drive: f32, sr: f32) -> f32 {
        let fc_c = fc.clamp(25.0, sr * 0.40);
        let g = (PI * fc_c / sr).tan().clamp(0.0005, 3.2);
        let big_g = g / (1.0 + g);
        let k = res.clamp(0.0, 1.0) * 3.85;

        // Predict feedback cleanly to avoid instability at high cutoff/resonance
        let g2 = big_g * big_g;
        let g4 = g2 * g2;
        let s_pred = g2 * big_g * self.s[0]
            + g2 * self.s[1]
            + big_g * self.s[2]
            + self.s[3];

        let comp = 1.0 + 0.45 * k;
        let driven = (x * (1.0 + 1.8 * drive) * comp).tanh();
        let u = ((driven - k * s_pred) / (1.0 + k * g4)).tanh();

        let mut sig = u;
        for st in &mut self.s {
            let v = (sig - *st) * big_g;
            let y = (v + *st).tanh();
            *st = (y + v).clamp(-3.0, 3.0);
            sig = y;
        }
        sig
    }
}

/// Parallel 3-formant A-E-I-O-U vowel morpher.
#[derive(Debug, Clone, Copy)]
struct VowelFormantCore {
    f1: TptSvf,
    f2: TptSvf,
    f3: TptSvf,
}

impl VowelFormantCore {
    const fn new() -> Self {
        Self {
            f1: TptSvf::new(),
            f2: TptSvf::new(),
            f3: TptSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.f1.clear();
        self.f2.clear();
        self.f3.clear();
    }

    #[inline]
    fn process(&mut self, x: f32, cutoff_hz: f32, res: f32, morph: f32, sr: f32) -> f32 {
        let pos = morph.clamp(0.0, 1.0) * 4.0;
        let idx0 = (pos.floor() as usize).min(3);
        let frac = pos - idx0 as f32;
        let a = VOWEL_FORMANTS[idx0];
        let b = VOWEL_FORMANTS[idx0 + 1];

        // Scale formants musically with cutoff around 1000 Hz
        let pitch_scale = (cutoff_hz / 1000.0).clamp(0.35, 3.0);
        let fc1 = (a[0] + frac * (b[0] - a[0])) * pitch_scale;
        let fc2 = (a[1] + frac * (b[1] - a[1])) * pitch_scale;
        let fc3 = (a[2] + frac * (b[2] - a[2])) * pitch_scale;

        let q = 3.5 + res.clamp(0.0, 1.0) * 10.5;
        let y1 = self.f1.process_bp12(x, fc1, q, sr);
        let y2 = self.f2.process_bp12(x, fc2, q * 1.15, sr);
        let y3 = self.f3.process_bp12(x, fc3, q * 1.3, sr);

        (1.0 * y1 + 0.72 * y2 + 0.42 * y3) * 0.95
    }
}

/// Pitched fractional-delay comb resonator (zero heap allocations).
#[derive(Debug, Clone)]
struct CombResonatorCore {
    buf: [f32; COMB_BUF_LEN],
    idx: usize,
    lp_state: f32,
}

impl CombResonatorCore {
    fn new() -> Self {
        Self {
            buf: [0.0; COMB_BUF_LEN],
            idx: 0,
            lp_state: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.lp_state = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, fc: f32, res: f32, drive: f32, sr: f32) -> f32 {
        let freq = fc.clamp(48.0, (sr * 0.25).min(6000.0));
        let delay = (sr / freq).clamp(4.0, (COMB_BUF_LEN - 4) as f32);
        let fl = delay.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & COMB_BUF_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & COMB_BUF_MASK;
        let frac = delay - fl;
        let delayed = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);

        // Sample-rate-invariant HF damping in comb feedback path
        let damp_a = (-TAU * 6500.0 / sr).exp().clamp(0.1, 0.97);
        self.lp_state = (1.0 - damp_a) * delayed + damp_a * self.lp_state;

        let fb = (0.15 + 0.78 * res.clamp(0.0, 1.0)).clamp(0.0, 0.94);
        let write_val = (x + fb * self.lp_state * (1.0 + 0.35 * drive)).tanh();

        self.buf[self.idx] = write_val;
        self.idx = (self.idx + 1) & COMB_BUF_MASK;
        0.55 * x + 0.65 * self.lp_state
    }
}

/// Single channel filter bank inside a slot (supports all 9 topologies).
#[derive(Debug, Clone)]
struct ChannelFilter {
    svf: TptSvf,
    diode: DiodeScreamCore,
    ladder: Ladder24Core,
    vowel: VowelFormantCore,
    comb: CombResonatorCore,
}

impl ChannelFilter {
    fn new() -> Self {
        Self {
            svf: TptSvf::new(),
            diode: DiodeScreamCore::new(),
            ladder: Ladder24Core::new(),
            vowel: VowelFormantCore::new(),
            comb: CombResonatorCore::new(),
        }
    }

    fn clear(&mut self) {
        self.svf.clear();
        self.diode.clear();
        self.ladder.clear();
        self.vowel.clear();
        self.comb.clear();
    }

    #[inline]
    fn process(
        &mut self,
        x: f32,
        ftype: FilterLabType,
        fc: f32,
        res: f32,
        drive: f32,
        morph: f32,
        sr: f32,
    ) -> f32 {
        let q = 0.65 + res.clamp(0.0, 1.0) * 11.5;
        let pre = if drive > 0.01 && !matches!(ftype, FilterLabType::DiodeScream | FilterLabType::Ladder24Warm) {
            let g = 1.0 + 1.8 * drive;
            (x * g).tanh() / g.tanh()
        } else {
            x
        };
        match ftype {
            FilterLabType::ZdfLp12 => self.svf.process_lp12(pre, fc, q, sr),
            FilterLabType::ZdfLp24 => self.svf.process_lp24(pre, fc, q, sr),
            FilterLabType::ZdfBp12 => self.svf.process_bp12(pre, fc, q, sr),
            FilterLabType::ZdfHp12 => self.svf.process_hp12(pre, fc, q, sr),
            FilterLabType::ZdfNotch => self.svf.process_notch(pre, fc, q, sr),
            FilterLabType::DiodeScream => self.diode.process(x, fc, res, drive, sr),
            FilterLabType::Ladder24Warm => self.ladder.process(x, fc, res, drive, sr),
            FilterLabType::VowelFormant => self.vowel.process(pre, fc, res, morph, sr),
            FilterLabType::CombResonator => self.comb.process(pre, fc, res, drive, sr),
        }
    }
}

/// Independent stereo resonant filter slot with per-slot Pan and Level.
#[derive(Debug, Clone)]
struct FilterSlot {
    left: ChannelFilter,
    right: ChannelFilter,
    pan: f32,   // -1.0..=1.0
    level: f32, // 0.0..=1.0
}

impl FilterSlot {
    fn new(pan: f32, level: f32) -> Self {
        Self {
            left: ChannelFilter::new(),
            right: ChannelFilter::new(),
            pan,
            level,
        }
    }

    fn clear(&mut self) {
        self.left.clear();
        self.right.clear();
    }

    #[inline]
    fn process_stereo(
        &mut self,
        in_l: f32,
        in_r: f32,
        ftype: FilterLabType,
        fc_l: f32,
        fc_r: f32,
        res: f32,
        drive: f32,
        morph: f32,
        sr: f32,
    ) -> (f32, f32) {
        let yl = self.left.process(in_l, ftype, fc_l, res, drive, morph, sr);
        let yr = self.right.process(in_r, ftype, fc_r, res, drive, morph, sr);
        // Constant-power-like pan scaling
        let p = self.pan.clamp(-1.0, 1.0);
        let gl = (0.7071 * (1.0 - 0.5 * p)).clamp(0.25, 1.0) * self.level;
        let gr = (0.7071 * (1.0 + 0.5 * p)).clamp(0.25, 1.0) * self.level;
        (yl * gl, yr * gr)
    }
}

#[inline]
fn coeff_from_ms(ms: f32, sr: f32) -> f32 {
    let tau_s = (ms * 0.001).max(1e-5);
    (-1.0 / (tau_s * sr.max(8000.0))).exp().clamp(0.0, 0.99999)
}

#[inline]
fn safety_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.90 {
        x
    } else {
        let over = (ax - 0.90) / 0.10;
        x.signum() * (0.90 + 0.10 * over.tanh())
    }
}

// ---------------------------------------------------------------------------
// SympFilterLab Processor
// ---------------------------------------------------------------------------

/// 4-slot creative resonant filter & rhythmic modulator implementing `SympEffect`.
#[derive(Debug, Clone)]
pub struct SympFilterLab {
    sample_rate: f32,
    params: [f32; FILTERLAB_PARAM_COUNT],

    slots: [FilterSlot; FILTERLAB_SLOTS],

    // Modulators
    lfo_phase: f32,
    env_follower: f32,
    seq_phase: f32,
    seq_step: usize,
    seq_smooth: f32,

    // Warmth ADAA1 output stage
    warm_l: Adaa1Tanh,
    warm_r: Adaa1Tanh,
}

impl SympFilterLab {
    /// Construct a new `SympFilterLab` at `sample_rate` Hz (loaded with preset 0).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut defaults = [0.0; FILTERLAB_PARAM_COUNT];
        let mut i = 0;
        while i < FILTERLAB_PARAM_COUNT {
            defaults[i] = FILTERLAB_PARAM_SPECS[i].default;
            i += 1;
        }
        let mut fx = Self {
            sample_rate: sr,
            params: defaults,
            slots: [
                FilterSlot::new(-0.35, 1.0),
                FilterSlot::new(0.35, 0.95),
                FilterSlot::new(-0.75, 0.85),
                FilterSlot::new(0.75, 0.85),
            ],
            lfo_phase: 0.0,
            env_follower: 0.0,
            seq_phase: 0.0,
            seq_step: 0,
            seq_smooth: 0.0,
            warm_l: Adaa1Tanh::new(),
            warm_r: Adaa1Tanh::new(),
        };
        fx.load_preset(0);
        fx
    }

    #[inline]
    pub fn routing(&self) -> FilterRouting {
        FilterRouting::from_index(self.params[0].round() as usize)
    }

    #[inline]
    pub fn filter_type(&self) -> FilterLabType {
        FilterLabType::from_index(self.params[1].round() as usize)
    }

    /// Update per-slot pan positions from `Stereo Spread`.
    #[inline]
    fn update_slot_pans(&mut self) {
        let spread = self.params[6].clamp(0.0, 1.0);
        self.slots[0].pan = -0.35 * spread;
        self.slots[1].pan = 0.35 * spread;
        self.slots[2].pan = -0.85 * spread;
        self.slots[3].pan = 0.85 * spread;
    }
}

impl SympEffect for SympFilterLab {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.filterlab"
    }

    fn display_name(&self) -> &'static str {
        "SYMP FilterLab"
    }

    fn category(&self) -> &'static str {
        "Filter"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &FILTERLAB_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < FILTERLAB_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < FILTERLAB_PARAM_COUNT && value.is_finite() {
            self.params[idx] = FILTERLAB_PARAM_SPECS[idx].clamp(value);
            if idx == 6 {
                self.update_slot_pans();
            }
        }
    }

    fn preset_count(&self) -> usize {
        FILTERLAB_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(FILTERLAB_PRESET_COUNT - 1);
        let p = &FILTERLAB_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(FILTERLAB_PRESET_COUNT - 1);
        let p = &FILTERLAB_PRESETS[idx];
        let mut i = 0;
        while i < FILTERLAB_PARAM_COUNT {
            self.params[i] = FILTERLAB_PARAM_SPECS[i].clamp(p.params[i]);
            i += 1;
        }
        self.update_slot_pans();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.clamp(8000.0, 384_000.0);
    }

    fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.clear();
        }
        self.lfo_phase = 0.0;
        self.env_follower = 0.0;
        self.seq_phase = 0.0;
        self.seq_step = 0;
        self.seq_smooth = 0.0;
        self.warm_l.clear();
        self.warm_r.clear();
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let len = l.len().min(r.len());
        let sr = self.sample_rate;
        let routing = self.routing();
        let ftype = self.filter_type();

        let base_cut = self.params[2];
        let res = self.params[3];
        let drive = self.params[4];
        let base_morph = self.params[5];
        let spread = self.params[6];
        let lfo_rate = self.params[7];
        let lfo_depth = self.params[8];
        let lfo_phase_rad = self.params[9] * (PI / 180.0);
        let env_amt = self.params[10];
        let env_rev = self.params[11] >= 0.5;
        let seq_on = self.params[12] >= 0.5;
        let seq_rate = self.params[13];
        let seq_pat = (self.params[14].round() as usize).min(7);
        let slot2_ratio = 2.0_f32.powf(self.params[15] / 12.0);
        let slot3_ratio = 2.0_f32.powf(-0.5 * self.params[15] / 12.0);
        let slot4_ratio = 2.0_f32.powf(0.5 * self.params[15] / 12.0);
        let ms_bal = self.params[16];
        let mix = self.params[17];
        let warmth = self.params[18];
        let out_gain = self.params[19];

        let env_atk_a = coeff_from_ms(4.5, sr);
        let env_rel_a = coeff_from_ms(115.0, sr);
        let seq_slew_a = coeff_from_ms(6.0, sr);
        let lfo_inc = lfo_rate / sr;
        let seq_inc = seq_rate / sr;
        let max_fc = (sr * 0.43).min(19_000.0);

        for i in 0..len {
            let dry_l = if l[i].is_finite() { l[i] } else { 0.0 };
            let dry_r = if r[i].is_finite() { r[i] } else { 0.0 };

            // 1. Envelope follower (stereo peak)
            let det = dry_l.abs().max(dry_r.abs());
            let env_c = if det > self.env_follower { env_atk_a } else { env_rel_a };
            self.env_follower = env_c * self.env_follower + (1.0 - env_c) * det;
            let env_oct = if env_rev {
                -env_amt * 3.8 * (self.env_follower * 2.2).min(1.0)
            } else {
                env_amt * 3.8 * (self.env_follower * 2.2).min(1.0)
            };

            // 2. Quadrature Stereo LFO
            let lfo_l = (self.lfo_phase * TAU).sin();
            let lfo_r = (self.lfo_phase * TAU + lfo_phase_rad).sin();
            self.lfo_phase += lfo_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }

            // 3. 16-Step Rhythmic Filter Sequencer
            let seq_oct = if seq_on {
                self.seq_phase += seq_inc;
                if self.seq_phase >= 1.0 {
                    self.seq_phase -= 1.0;
                    self.seq_step = (self.seq_step + 1) & 15;
                }
                let target = STEP_PATTERNS[seq_pat][self.seq_step] * 2.2;
                self.seq_smooth = seq_slew_a * self.seq_smooth + (1.0 - seq_slew_a) * target;
                self.seq_smooth
            } else {
                self.seq_smooth *= seq_slew_a;
                0.0
            };

            let spread_oct = spread * 0.45;
            let oct_l = lfo_l * lfo_depth * 2.6 + env_oct + seq_oct - spread_oct;
            let oct_r = lfo_r * lfo_depth * 2.6 + env_oct + seq_oct + spread_oct;

            let fc_l = (base_cut * 2.0_f32.powf(oct_l)).clamp(20.0, max_fc);
            let fc_r = (base_cut * 2.0_f32.powf(oct_r)).clamp(20.0, max_fc);

            let morph = (base_morph + 0.35 * lfo_l * lfo_depth + 0.25 * env_oct.clamp(-1.0, 1.0))
                .clamp(0.0, 1.0);

            // 4. Route through the 4 independent filter slots
            let (wet_l, wet_r) = match routing {
                FilterRouting::Serial => {
                    let (s0_l, s0_r) = self.slots[0].process_stereo(
                        dry_l, dry_r, ftype, fc_l, fc_r, res, drive, morph, sr,
                    );
                    let fc1_l = (fc_l * slot2_ratio).clamp(20.0, max_fc);
                    let fc1_r = (fc_r * slot2_ratio).clamp(20.0, max_fc);
                    // Feed-forward blend keeps resonant bandpass/formant musical at wide offsets
                    let (s1_l, s1_r) = self.slots[1].process_stereo(
                        0.75 * s0_l + 0.25 * dry_l,
                        0.75 * s0_r + 0.25 * dry_r,
                        ftype,
                        fc1_l,
                        fc1_r,
                        res * 0.72,
                        drive * 0.6,
                        morph,
                        sr,
                    );
                    let (s2_l, s2_r) = self.slots[2].process_stereo(
                        s1_l,
                        s1_r,
                        ftype,
                        (fc_l * slot3_ratio).clamp(20.0, max_fc),
                        (fc_r * slot3_ratio).clamp(20.0, max_fc),
                        res * 0.45,
                        drive * 0.3,
                        morph,
                        sr,
                    );
                    let (s3_l, s3_r) = self.slots[3].process_stereo(
                        s2_l,
                        s2_r,
                        ftype,
                        (fc_l * slot4_ratio).clamp(20.0, max_fc),
                        (fc_r * slot4_ratio).clamp(20.0, max_fc),
                        res * 0.35,
                        drive * 0.2,
                        morph,
                        sr,
                    );
                    (
                        0.55 * s0_l + 0.30 * s1_l + 0.15 * s3_l,
                        0.55 * s0_r + 0.30 * s1_r + 0.15 * s3_r,
                    )
                }
                FilterRouting::Parallel => {
                    let (a_l, a_r) = self.slots[0].process_stereo(
                        dry_l, dry_r, ftype, fc_l, fc_r, res, drive, morph, sr,
                    );
                    let (b_l, b_r) = self.slots[1].process_stereo(
                        dry_l,
                        dry_r,
                        ftype,
                        (fc_l * slot2_ratio).clamp(20.0, max_fc),
                        (fc_r * slot2_ratio).clamp(20.0, max_fc),
                        res,
                        drive,
                        morph,
                        sr,
                    );
                    let (c_l, c_r) = self.slots[2].process_stereo(
                        dry_l,
                        dry_r,
                        ftype,
                        (fc_l * slot3_ratio).clamp(20.0, max_fc),
                        (fc_r * slot3_ratio).clamp(20.0, max_fc),
                        res * 0.85,
                        drive,
                        (morph + 0.15).min(1.0),
                        sr,
                    );
                    let (d_l, d_r) = self.slots[3].process_stereo(
                        dry_l,
                        dry_r,
                        ftype,
                        (fc_l * slot4_ratio).clamp(20.0, max_fc),
                        (fc_r * slot4_ratio).clamp(20.0, max_fc),
                        res * 0.85,
                        drive,
                        (morph - 0.15).max(0.0),
                        sr,
                    );
                    (
                        0.52 * (a_l + b_l + c_l + d_l),
                        0.52 * (a_r + b_r + c_r + d_r),
                    )
                }
                FilterRouting::LeftRightSplit => {
                    let l0 = self.slots[0].left.process(dry_l, ftype, fc_l, res, drive, morph, sr);
                    let l2 = self.slots[2].left.process(
                        l0,
                        ftype,
                        (fc_l * slot3_ratio).clamp(20.0, max_fc),
                        res * 0.65,
                        drive * 0.5,
                        morph,
                        sr,
                    );
                    let r1 = self.slots[1].right.process(
                        dry_r,
                        ftype,
                        (fc_r * slot2_ratio).clamp(20.0, max_fc),
                        res,
                        drive,
                        morph,
                        sr,
                    );
                    let r3 = self.slots[3].right.process(
                        r1,
                        ftype,
                        (fc_r * slot4_ratio).clamp(20.0, max_fc),
                        res * 0.65,
                        drive * 0.5,
                        morph,
                        sr,
                    );
                    (0.65 * l0 + 0.45 * l2, 0.65 * r1 + 0.45 * r3)
                }
                FilterRouting::MidSideSplit => {
                    let mid = 0.70710678 * (dry_l + dry_r);
                    let side = 0.70710678 * (dry_l - dry_r);

                    let m0 = self.slots[0].left.process(mid, ftype, fc_l, res, drive, morph, sr);
                    let m2 = self.slots[2].left.process(
                        m0,
                        ftype,
                        (fc_l * slot3_ratio).clamp(20.0, max_fc),
                        res * 0.5,
                        drive * 0.4,
                        morph,
                        sr,
                    );
                    let s1 = self.slots[1].right.process(
                        side,
                        ftype,
                        (fc_r * slot2_ratio).clamp(20.0, max_fc),
                        res,
                        drive,
                        morph,
                        sr,
                    );
                    let s3 = self.slots[3].right.process(
                        s1,
                        ftype,
                        (fc_r * slot4_ratio).clamp(20.0, max_fc),
                        res * 0.5,
                        drive * 0.4,
                        morph,
                        sr,
                    );

                    let mid_out = (0.7 * m0 + 0.35 * m2) * (1.35 - 0.7 * ms_bal);
                    let side_out = (0.7 * s1 + 0.35 * s3) * (0.65 + 0.7 * ms_bal);
                    (
                        0.70710678 * (mid_out + side_out),
                        0.70710678 * (mid_out - side_out),
                    )
                }
            };

            // 5. Warmth ADAA1 output saturation, Dry/Wet blend, Output Gain & safety ceiling
            let (sat_l, sat_r) = if warmth > 0.01 {
                let wg = 1.0 + 1.8 * warmth;
                let norm = 1.0 / wg.tanh();
                (
                    self.warm_l.process(wet_l * wg) * norm,
                    self.warm_r.process(wet_r * wg) * norm,
                )
            } else {
                (wet_l, wet_r)
            };

            let out_l = (dry_l + mix * (sat_l - dry_l)) * out_gain;
            let out_r = (dry_r + mix * (sat_r - dry_r)) * out_gain;

            l[i] = safety_limit(out_l);
            r[i] = safety_limit(out_r);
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

    fn make_rich_signal(len: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; len];
        let mut r = vec![0.0_f32; len];
        for i in 0..len {
            let t = i as f32 / sr;
            // Saw-like harmonic-rich stereo signal
            let mut sl = 0.0_f32;
            let mut sr_val = 0.0_f32;
            for h in 1..=7 {
                let hf = h as f32;
                sl += (TAU * 130.81 * hf * t).sin() / hf;
                sr_val += (TAU * 131.40 * hf * t).sin() / hf;
            }
            l[i] = 0.35 * sl;
            r[i] = 0.35 * sr_val;
        }
        (l, r)
    }

    #[test]
    fn params_round_trip_and_clamp() {
        let mut fx = SympFilterLab::new(48_000.0);
        let specs = fx.param_specs();
        assert_eq!(specs.len(), 20);
        for spec in specs {
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                spec.min + 0.41 * (spec.max - spec.min)
            };
            fx.set_param(spec.id, mid);
            assert!(
                (fx.get_param(spec.id) - mid).abs() < 1e-4,
                "param {} round-trip mismatch",
                spec.name
            );
            fx.set_param(spec.id, spec.min - 100.0);
            assert!((fx.get_param(spec.id) - spec.min).abs() < 1e-4);
            fx.set_param(spec.id, spec.max + 100.0);
            assert!((fx.get_param(spec.id) - spec.max).abs() < 1e-4);
        }
    }

    #[test]
    fn all_presets_render_finite_bounded_audio() {
        let mut fx = SympFilterLab::new(48_000.0);
        assert_eq!(fx.preset_count(), 12);
        for p in 0..fx.preset_count() {
            fx.load_preset(p);
            fx.reset();
            let (mut l, mut r) = make_rich_signal(4096, 48_000.0);
            fx.process_stereo(&mut l, &mut r);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for (&sl, &sr_v) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_v.is_finite(), "non-finite in preset {p}");
                peak = peak.max(sl.abs()).max(sr_v.abs());
                energy += sl * sl + sr_v * sr_v;
            }
            assert!(peak <= 1.0 + 1e-6, "preset {p} exceeded peak 1.0: {peak}");
            assert!(energy > 1e-3, "preset {p} produced silence");
        }
    }

    #[test]
    fn diode_scream_stays_bounded_under_max_resonance() {
        let mut fx = SympFilterLab::new(48_000.0);
        fx.set_param(0, FilterRouting::Serial.as_f32());
        fx.set_param(1, FilterLabType::DiodeScream.as_f32());
        fx.set_param(2, 1200.0); // Cutoff
        fx.set_param(3, 1.0);    // Max resonance
        fx.set_param(4, 1.0);    // Max diode grit
        fx.set_param(8, 0.8);    // Strong LFO sweep
        fx.set_param(17, 1.0);   // 100% wet
        fx.set_param(18, 1.0);   // Max warmth
        fx.set_param(19, 1.5);   // Max output gain
        fx.reset();

        let (mut l, mut r) = make_rich_signal(8192, 48_000.0);
        fx.process_stereo(&mut l, &mut r);

        let mut peak = 0.0_f32;
        for (&sl, &sr_v) in l.iter().zip(r.iter()) {
            assert!(sl.is_finite() && sr_v.is_finite(), "DiodeScream produced NaN/Inf");
            peak = peak.max(sl.abs()).max(sr_v.abs());
        }
        assert!(
            peak <= 1.0 + 1e-6,
            "DiodeScream exceeded 1.0 under max resonance: {peak}"
        );
        assert!(peak > 0.1, "DiodeScream should actively self-oscillate/scream");
    }

    #[test]
    fn bit_determinism_across_reset() {
        let mut fx = SympFilterLab::new(48_000.0);
        fx.load_preset(11); // Stereo Acid Stepper
        let (mut l1, mut r1) = make_rich_signal(2048, 48_000.0);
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

        let mut fx48 = SympFilterLab::new(48_000.0);
        let mut fx96 = SympFilterLab::new(96_000.0);
        fx48.load_preset(0); // Warm Ladder Sweep
        fx96.load_preset(0);

        let (mut l48, mut r48) = make_rich_signal(n48, 48_000.0);
        let (mut l96, mut r96) = make_rich_signal(n96, 96_000.0);

        fx48.process_stereo(&mut l48, &mut r48);
        fx96.process_stereo(&mut l96, &mut r96);

        let rms48 = (l48[n48 / 2..].iter().map(|x| x * x).sum::<f32>() / (n48 / 2) as f32).sqrt();
        let rms96 = (l96[n96 / 2..].iter().map(|x| x * x).sum::<f32>() / (n96 / 2) as f32).sqrt();
        let diff_db = (20.0_f32 * (rms48 / rms96.max(1e-6)).log10()).abs();
        assert!(
            diff_db < 1.0,
            "48k vs 96k RMS diverged by {diff_db:.3} dB (rms48={rms48}, rms96={rms96})"
        );
    }

    #[test]
    fn zero_third_party_trademarks() {
        let fx = SympFilterLab::new(48_000.0);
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
