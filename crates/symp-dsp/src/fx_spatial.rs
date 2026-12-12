//! **SYMP Swarm** — Studio-Grade Stereo Swirling, 8-Voice Doppler Swarming,
//! Mid/Side Spatial Mixer, and Quadrature Hilbert Frequency Shifter.
//!
//! Pure-Rust, zero external dependencies, zero heap allocations in all real-time
//! paths (`process_stereo`, `set_param`, `load_preset`, `reset`). Implements
//! [`symp_model::SympEffect`] with 16 automatable parameters and 10 trademark-free
//! factory presets.
//!
//! ### Modes (`SwarmMode`)
//! 1. `DopplerSwarm` — 8 independent cubic-Hermite fractional-delay voices with
//!    deterministic random-walk + quadrature LFO Doppler modulation, constant-power
//!    stereo pan orbits, and binaural ITD micro-delays (`0.0..0.6 ms`).
//! 2. `HilbertFreqShift` — Multi-pole allpass Hilbert quadrature network (`I` + `Q`
//!    90° phase-split pair) performing true single-sideband (SSB) frequency shifting
//!    (`+shift_hz` Left / `-shift_hz` Right mirrored or parallel) with barberpole feedback.
//! 3. `DynamicStereoOrbit` — Dual L/R fast/slow envelope followers + constant-power
//!    auto-panner for transient widening or reverse-dynamic tail swelling.
//! 4. `MidSideSculpt` — Precision 4th-order Linkwitz-Riley (LR4) 2-way bass crossover
//!    anchoring sub-bass dead center while sculpting Mid gain, Side width, Side Haas
//!    micro-delay spread, and Side swirling above `mono_bass_hz`.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{FRAC_PI_2, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEffect};

use crate::primitives::{CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::space::soft_limit;

/// Stable reverse-DNS identifier for SYMP Swarm.
pub const SWARM_EFFECT_ID: &str = "org.symp.fx.swarm";
/// Clean display name for SYMP Swarm.
pub const SWARM_DISPLAY_NAME: &str = "SYMP Swarm";
/// Effect category for SYMP Swarm.
pub const SWARM_CATEGORY: &str = "Spatial";

/// Maximum number of simultaneous Doppler swarm voices.
pub const MAX_SWARM_VOICES: usize = 8;

/// Power-of-two stereo delay line length (~85 ms at 96 kHz, ~170 ms at 48 kHz).
const SWARM_BUF_LEN: usize = 8192;
const SWARM_BUF_MASK: usize = SWARM_BUF_LEN - 1;

/// Deterministic PRNG seed for bit-identical replay across platforms and resets.
const SWARM_RNG_SEED: u64 = 0x5359_4D50_5357_524D;

/// Mutually incommensurate base delay times (ms) for the 8 Doppler swarm voices.
const VOICE_BASE_DELAY_MS: [f32; MAX_SWARM_VOICES] = [
    7.3, 10.7, 14.1, 17.9, 21.3, 25.7, 29.9, 34.3,
];

/// Polyrhythmic LFO rate multipliers for the 8 Doppler swarm voices.
const VOICE_RATE_RATIOS: [f32; MAX_SWARM_VOICES] = [
    0.79, 0.89, 0.97, 1.03, 1.09, 1.17, 1.27, 1.37,
];

/// Operating mode for [`SympSwarm`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwarmMode {
    /// 8-voice Hermite fractional-delay Doppler swarm with binaural ITD orbits.
    DopplerSwarm = 0,
    /// Quadrature allpass Hilbert single-sideband stereo frequency shifter.
    HilbertFreqShift = 1,
    /// Dynamic envelope-driven stereo orbit / transient widener / reverse tail swell.
    DynamicStereoOrbit = 2,
    /// Precision LR4 mono-bass crossover with Mid/Side sculpt, Haas spread & Side swirl.
    MidSideSculpt = 3,
}

impl SwarmMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::DopplerSwarm,
            1 => Self::HilbertFreqShift,
            2 => Self::DynamicStereoOrbit,
            _ => Self::MidSideSculpt,
        }
    }
}

/// Parameter ID constants for [`SympSwarm`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwarmParam {
    Mode = 0,
    SwarmVoices = 1,
    SwirlRateHz = 2,
    DopplerDepth = 3,
    OrbitWidth = 4,
    BinauralItdMs = 5,
    FreqShiftHz = 6,
    StereoShiftMirror = 7,
    MonoBassHz = 8,
    MidGain = 9,
    SideWidth = 10,
    DynamicWiden = 11,
    ReverseDynamic = 12,
    Feedback = 13,
    WetDryMix = 14,
    OutputGain = 15,
}

/// Total number of automatable parameters on [`SympSwarm`].
pub const SWARM_PARAM_COUNT: usize = 16;

/// Complete 16-parameter control surface for [`SympSwarm`].
pub const SWARM_PARAMS: [ParamSpec; SWARM_PARAM_COUNT] = [
    ParamSpec::new(0,  "Mode",                "Mode",    0.0,   3.0,   0.0,   "",   true),
    ParamSpec::new(1,  "Swarm Voices",        "Swarm",   2.0,   8.0,   6.0,   "",   true),
    ParamSpec::new(2,  "Swirl Rate Hz",       "Swarm",   0.02,  8.0,   0.45,  "Hz", false),
    ParamSpec::new(3,  "Doppler Depth",       "Swarm",   0.0,   1.0,   0.45,  "",   false),
    ParamSpec::new(4,  "Orbit Width",         "Swarm",   0.0,   1.0,   0.80,  "",   false),
    ParamSpec::new(5,  "Binaural ITD ms",     "Swarm",   0.0,   0.6,   0.35,  "ms", false),
    ParamSpec::new(6,  "Freq Shift Hz",       "Hilbert", -20.0, 20.0,  1.5,   "Hz", false),
    ParamSpec::new(7,  "Stereo Shift Mirror", "Hilbert", 0.0,   1.0,   1.0,   "",   true),
    ParamSpec::new(8,  "Mono Bass Hz",        "MidSide", 60.0,  300.0, 120.0, "Hz", false),
    ParamSpec::new(9,  "Mid Gain",            "MidSide", 0.0,   2.0,   1.0,   "x",  false),
    ParamSpec::new(10, "Side Width",          "MidSide", 0.0,   2.0,   1.2,   "x",  false),
    ParamSpec::new(11, "Dynamic Widen",       "Orbit",   0.0,   1.0,   0.35,  "",   false),
    ParamSpec::new(12, "Reverse Dynamic",     "Orbit",   0.0,   1.0,   0.0,   "",   true),
    ParamSpec::new(13, "Feedback",            "Global",  0.0,   0.85,  0.25,  "",   false),
    ParamSpec::new(14, "Wet/Dry Mix",         "Global",  0.0,   1.0,   0.55,  "",   false),
    ParamSpec::new(15, "Output Gain",         "Global",  0.0,   2.0,   1.0,   "x",  false),
];

/// Static factory preset definition for [`SympSwarm`].
#[derive(Debug, Clone, Copy)]
pub struct SwarmPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; SWARM_PARAM_COUNT],
}

/// Number of factory presets in [`SWARM_PRESETS`].
pub const SWARM_PRESET_COUNT: usize = 10;

/// 10 trademark-free factory presets showcasing all 4 spatial engines.
pub const SWARM_PRESETS: [SwarmPreset; SWARM_PRESET_COUNT] = [
    SwarmPreset {
        name: "8-Voice Psychedelic Swarm",
        category: "Swarm",
        // mode, voices, rate, doppler, orbit, itd, shift, mirror, bass, mid, side, dyn, rev, fb, mix, gain
        params: [0.0, 8.0, 0.55, 0.62, 0.92, 0.42, 0.0, 1.0, 110.0, 1.0, 1.25, 0.25, 0.0, 0.36, 0.68, 1.0],
    },
    SwarmPreset {
        name: "3D Binaural Head Orbit",
        category: "Binaural",
        params: [0.0, 6.0, 0.38, 0.36, 1.00, 0.58, 0.0, 1.0, 130.0, 1.0, 1.35, 0.20, 0.0, 0.22, 0.72, 1.0],
    },
    SwarmPreset {
        name: "Stereo Hilbert Barberpole",
        category: "Hilbert",
        params: [1.0, 6.0, 0.25, 0.15, 0.85, 0.18, 2.8, 1.0, 100.0, 1.0, 1.20, 0.10, 0.0, 0.44, 0.65, 1.0],
    },
    SwarmPreset {
        name: "Mid/Side High Swirl",
        category: "MidSide",
        params: [3.0, 6.0, 0.65, 0.48, 0.88, 0.28, 1.2, 1.0, 150.0, 1.0, 1.60, 0.20, 0.0, 0.28, 0.75, 1.0],
    },
    SwarmPreset {
        name: "Transient Auto-Widen",
        category: "Orbit",
        params: [2.0, 4.0, 0.30, 0.28, 0.60, 0.24, 0.0, 1.0, 125.0, 1.0, 1.05, 0.85, 0.0, 0.15, 0.70, 1.0],
    },
    SwarmPreset {
        name: "Reverse Tail Spread",
        category: "Orbit",
        params: [2.0, 6.0, 0.42, 0.35, 0.78, 0.32, 0.0, 1.0, 135.0, 1.0, 1.25, 0.90, 1.0, 0.34, 0.78, 1.0],
    },
    SwarmPreset {
        name: "Hypnotic L/R Pendulum",
        category: "Orbit",
        params: [2.0, 4.0, 0.85, 0.22, 0.95, 0.30, 0.0, 1.0, 115.0, 1.0, 1.15, 0.40, 0.0, 0.24, 0.82, 1.0],
    },
    SwarmPreset {
        name: "Mono-Safe Super Wide",
        category: "MidSide",
        params: [3.0, 6.0, 0.18, 0.20, 0.70, 0.00, 0.0, 1.0, 180.0, 1.05, 1.85, 0.15, 0.0, 0.12, 0.85, 1.0],
    },
    SwarmPreset {
        name: "Micro-Pitch Cloud Thickener",
        category: "Swarm",
        params: [0.0, 8.0, 0.22, 0.26, 0.75, 0.20, 0.0, 1.0, 120.0, 1.0, 1.15, 0.10, 0.0, 0.18, 0.46, 1.0],
    },
    SwarmPreset {
        name: "Alien Stereo Shift",
        category: "Hilbert",
        params: [1.0, 6.0, 0.90, 0.40, 0.95, 0.25, 14.5, 1.0, 95.0, 0.95, 1.35, 0.25, 0.0, 0.56, 0.78, 1.0],
    },
];

/// Fixed-size ring buffer with cubic Hermite (Catmull-Rom) fractional-delay readout.
#[derive(Clone)]
struct HermiteDelayLine {
    buf: [f32; SWARM_BUF_LEN],
    write_idx: usize,
}

impl HermiteDelayLine {
    fn new() -> Self {
        Self {
            buf: [0.0; SWARM_BUF_LEN],
            write_idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = if x.is_finite() { x } else { 0.0 };
        self.write_idx = (self.write_idx + 1) & SWARM_BUF_MASK;
    }

    /// 4-point cubic Hermite interpolation at `delay_samples` behind the most recently written sample.
    #[inline]
    fn read_hermite(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(2.0, (SWARM_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let frac = d - fl;
        let i1 = fl as usize;

        // `write_idx - 1` is the most recently pushed sample (delay = 1).
        let base = self.write_idx.wrapping_sub(i1);
        let y0 = self.buf[base.wrapping_add(1) & SWARM_BUF_MASK];
        let y1 = self.buf[base & SWARM_BUF_MASK];
        let y2 = self.buf[base.wrapping_sub(1) & SWARM_BUF_MASK];
        let y3 = self.buf[base.wrapping_sub(2) & SWARM_BUF_MASK];

        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

/// 2nd-order real-pole allpass section `H(z) = (c - z^-2) / (1 - c * z^-2)` in `f64`
/// for ultra-low quantization noise at high sample rates.
#[derive(Debug, Clone, Copy)]
struct Allpass2 {
    c: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Allpass2 {
    const fn new(coeff: f64) -> Self {
        Self {
            c: coeff,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.c * (x + self.y2) - self.x2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Wideband allpass Hilbert transform quadrature pair (`I` + `Q`, < 0.7° phase error
/// from 40 Hz to 20 kHz across 48 kHz and 96 kHz, > 48 dB image rejection).
#[derive(Debug, Clone, Copy)]
struct HilbertPair {
    branch_i: [Allpass2; 4],
    branch_q: [Allpass2; 4],
    delay_i: f64,
}

impl HilbertPair {
    const COEFF_I: [f64; 4] = [
        0.692_387_8 * 0.692_387_8,
        0.936_065_432_295_9 * 0.936_065_432_295_9,
        0.988_229_522_686_0 * 0.988_229_522_686_0,
        0.998_748_845_273_7 * 0.998_748_845_273_7,
    ];
    const COEFF_Q: [f64; 4] = [
        0.402_192_116_242_6 * 0.402_192_116_242_6,
        0.856_171_088_242_0 * 0.856_171_088_242_0,
        0.972_290_954_565_1 * 0.972_290_954_565_1,
        0.995_288_479_127_8 * 0.995_288_479_127_8,
    ];

    const fn new() -> Self {
        Self {
            branch_i: [
                Allpass2::new(Self::COEFF_I[0]),
                Allpass2::new(Self::COEFF_I[1]),
                Allpass2::new(Self::COEFF_I[2]),
                Allpass2::new(Self::COEFF_I[3]),
            ],
            branch_q: [
                Allpass2::new(Self::COEFF_Q[0]),
                Allpass2::new(Self::COEFF_Q[1]),
                Allpass2::new(Self::COEFF_Q[2]),
                Allpass2::new(Self::COEFF_Q[3]),
            ],
            delay_i: 0.0,
        }
    }

    fn clear(&mut self) {
        for s in &mut self.branch_i {
            s.clear();
        }
        for s in &mut self.branch_q {
            s.clear();
        }
        self.delay_i = 0.0;
    }

    /// Returns `(i, q)` quadrature analytic pair for `x`.
    #[inline]
    fn process(&mut self, x: f32) -> (f32, f32) {
        let xd = x as f64;
        let mut i_val = self.delay_i;
        self.delay_i = xd;
        for stage in &mut self.branch_i {
            i_val = stage.process(i_val);
        }
        let mut q_val = xd;
        for stage in &mut self.branch_q {
            q_val = stage.process(q_val);
        }
        (i_val as f32, q_val as f32)
    }
}

/// Precision 4th-order Linkwitz-Riley (LR4, 24 dB/oct) 2-way crossover built from
/// cascaded Butterworth [`CytomicSvf`] stages (`Q = 1 / sqrt(2)`).
///
/// `low + high` sums flat (0 dB magnitude) with zero phase cancellation at crossover.
#[derive(Debug, Clone, Copy)]
struct LinkwitzRiley4 {
    lp1: CytomicSvf,
    lp2: CytomicSvf,
    hp1: CytomicSvf,
    hp2: CytomicSvf,
}

impl LinkwitzRiley4 {
    const BUTTERWORTH_Q: f32 = core::f32::consts::FRAC_1_SQRT_2;

    const fn new() -> Self {
        Self {
            lp1: CytomicSvf::new(),
            lp2: CytomicSvf::new(),
            hp1: CytomicSvf::new(),
            hp2: CytomicSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.lp1.clear();
        self.lp2.clear();
        self.hp1.clear();
        self.hp2.clear();
    }

    #[inline]
    fn split(&mut self, x: f32, cutoff_hz: f32, sr: f32) -> (f32, f32) {
        let lp = self.lp1.process(x, cutoff_hz, Self::BUTTERWORTH_Q, SvfMode::Lp12, sr);
        let low = self.lp2.process(lp, cutoff_hz, Self::BUTTERWORTH_Q, SvfMode::Lp12, sr);
        let hp = self.hp1.process(x, cutoff_hz, Self::BUTTERWORTH_Q, SvfMode::Hp12, sr);
        let high = self.hp2.process(hp, cutoff_hz, Self::BUTTERWORTH_Q, SvfMode::Hp12, sr);
        (low, high)
    }
}

/// Per-voice oscillator and smooth random-walk state for `DopplerSwarm`.
#[derive(Debug, Clone, Copy)]
struct SwarmVoiceState {
    lfo_phase: f32,
    rw_val: f32,
    rw_target: f32,
    rw_countdown: u32,
}

impl SwarmVoiceState {
    const fn new(initial_phase: f32) -> Self {
        Self {
            lfo_phase: initial_phase,
            rw_val: 0.0,
            rw_target: 0.0,
            rw_countdown: 0,
        }
    }
}

/// **SYMP Swarm** — Stereo Swirling, 8-Voice Doppler Swarm, Mid/Side Spatial Mixer,
/// and Quadrature Hilbert Frequency Shifter implementing [`SympEffect`].
#[derive(Clone)]
pub struct SympSwarm {
    sample_rate: f32,
    params: [f32; SWARM_PARAM_COUNT],
    smooth: [f32; SWARM_PARAM_COUNT],
    smooth_coeff: f32,

    // Shared stereo Hermite delay lines (used by DopplerSwarm, Hilbert feedback, Orbit tail, M/S Haas)
    delay_l: HermiteDelayLine,
    delay_r: HermiteDelayLine,

    // 8 independent Doppler swarm voices
    voices: [SwarmVoiceState; MAX_SWARM_VOICES],
    rng: DetRng,

    // Hilbert quadrature frequency shifter state
    hilbert_l: HilbertPair,
    hilbert_r: HilbertPair,
    shift_phase_l: f64,
    shift_phase_r: f64,
    hilbert_fb_l: f32,
    hilbert_fb_r: f32,

    // Dynamic stereo orbit envelope followers & auto-pan LFO
    env_fast_l: f32,
    env_fast_r: f32,
    env_slow_l: f32,
    env_slow_r: f32,
    orbit_phase: f32,

    // Mid/Side sculpt internal LR4 crossover & side-swirl Hilbert/LFO
    ms_xover_l: LinkwitzRiley4,
    ms_xover_r: LinkwitzRiley4,
    ms_side_hilbert: HilbertPair,
    ms_side_phase: f64,

    // Feedback damping filters
    fb_damp_l: CytomicSvf,
    fb_damp_r: CytomicSvf,

    // Universal output mono-bass anchor LR4 crossover & DC blockers
    out_xover_l: LinkwitzRiley4,
    out_xover_r: LinkwitzRiley4,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    // Cached feedback taps for non-delay feedback
    last_wet_l: f32,
    last_wet_r: f32,
    denormal_flip: f32,
}

impl SympSwarm {
    /// Create a new [`SympSwarm`] processor initialized to Preset 0 (`8-Voice Psychedelic Swarm`).
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.clamp(8_000.0, 384_000.0);
        let mut defaults = [0.0_f32; SWARM_PARAM_COUNT];
        let mut i = 0;
        while i < SWARM_PARAM_COUNT {
            defaults[i] = SWARM_PARAMS[i].default;
            i += 1;
        }

        let mut fx = Self {
            sample_rate: sr,
            params: defaults,
            smooth: defaults,
            smooth_coeff: Self::calc_smooth_coeff(sr),
            delay_l: HermiteDelayLine::new(),
            delay_r: HermiteDelayLine::new(),
            voices: Self::initial_voices(),
            rng: DetRng::new(SWARM_RNG_SEED),
            hilbert_l: HilbertPair::new(),
            hilbert_r: HilbertPair::new(),
            shift_phase_l: 0.0,
            shift_phase_r: 0.0,
            hilbert_fb_l: 0.0,
            hilbert_fb_r: 0.0,
            env_fast_l: 0.0,
            env_fast_r: 0.0,
            env_slow_l: 0.0,
            env_slow_r: 0.0,
            orbit_phase: 0.0,
            ms_xover_l: LinkwitzRiley4::new(),
            ms_xover_r: LinkwitzRiley4::new(),
            ms_side_hilbert: HilbertPair::new(),
            ms_side_phase: 0.0,
            fb_damp_l: CytomicSvf::new(),
            fb_damp_r: CytomicSvf::new(),
            out_xover_l: LinkwitzRiley4::new(),
            out_xover_r: LinkwitzRiley4::new(),
            dc_l: SrDcBlocker::new(sr, 12.0),
            dc_r: SrDcBlocker::new(sr, 12.0),
            last_wet_l: 0.0,
            last_wet_r: 0.0,
            denormal_flip: 1e-24,
        };
        fx.load_preset(0);
        fx.reset();
        fx
    }

    #[inline]
    fn calc_smooth_coeff(sr: f32) -> f32 {
        // 12 ms sample-rate-invariant smoothing time constant
        1.0 - (-1.0 / (0.012 * sr.max(8_000.0))).exp()
    }

    const fn initial_voices() -> [SwarmVoiceState; MAX_SWARM_VOICES] {
        [
            SwarmVoiceState::new(0.0 / 8.0),
            SwarmVoiceState::new(1.0 / 8.0),
            SwarmVoiceState::new(2.0 / 8.0),
            SwarmVoiceState::new(3.0 / 8.0),
            SwarmVoiceState::new(4.0 / 8.0),
            SwarmVoiceState::new(5.0 / 8.0),
            SwarmVoiceState::new(6.0 / 8.0),
            SwarmVoiceState::new(7.0 / 8.0),
        ]
    }

    /// Current operating mode.
    #[inline]
    pub fn mode(&self) -> SwarmMode {
        SwarmMode::from_u32(self.params[SwarmParam::Mode as usize].round() as u32)
    }

    #[inline]
    fn snap_smoothers(&mut self) {
        self.smooth = self.params;
    }

    #[inline]
    fn step_smoothers(&mut self) {
        let a = self.smooth_coeff;
        for i in 0..SWARM_PARAM_COUNT {
            if SWARM_PARAMS[i].is_stepped {
                self.smooth[i] = self.params[i];
            } else {
                self.smooth[i] += a * (self.params[i] - self.smooth[i]);
            }
        }
    }

    /// Mode 0: 8-Voice Hermite Fractional-Delay Doppler Swarm with Binaural ITD.
    #[inline]
    fn process_doppler_swarm(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let sr_ms = sr * 0.001;
        let inv_sr = 1.0 / sr;
        let max_delay = (SWARM_BUF_LEN - 6) as f32;

        let num_voices = (self.smooth[SwarmParam::SwarmVoices as usize].round() as usize)
            .clamp(2, MAX_SWARM_VOICES);
        let rate_hz = self.smooth[SwarmParam::SwirlRateHz as usize];
        let doppler_depth = self.smooth[SwarmParam::DopplerDepth as usize];
        let orbit_width = self.smooth[SwarmParam::OrbitWidth as usize];
        let itd_samps = self.smooth[SwarmParam::BinauralItdMs as usize] * sr_ms;
        let feedback = self.smooth[SwarmParam::Feedback as usize] * 0.70;

        // Damped cross-coupled feedback into stereo delay lines
        let fb_l = self.fb_damp_l.process(
            0.72 * self.last_wet_l + 0.28 * self.last_wet_r,
            6_800.0,
            0.7071,
            SvfMode::Lp12,
            sr,
        );
        let fb_r = self.fb_damp_r.process(
            0.72 * self.last_wet_r + 0.28 * self.last_wet_l,
            6_800.0,
            0.7071,
            SvfMode::Lp12,
            sr,
        );

        self.delay_l.push(soft_limit(in_l + feedback * fb_l));
        self.delay_r.push(soft_limit(in_r + feedback * fb_r));

        // Sample-rate-invariant random-walk slew (~1.1 Hz)
        let rw_slew = 1.0 - (-TAU * 1.1 * inv_sr).exp();
        let rw_period = (0.38 * sr) as u32;

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;

        for v in 0..num_voices {
            let voice = &mut self.voices[v];

            // Advance quadrature LFO
            voice.lfo_phase += rate_hz * VOICE_RATE_RATIOS[v] * inv_sr;
            if voice.lfo_phase >= 1.0 {
                voice.lfo_phase -= 1.0;
            }
            let angle = voice.lfo_phase * TAU;
            let (lfo_sin, lfo_cos) = angle.sin_cos();

            // Deterministic smooth random walk for organic micro-pitch Doppler drift
            if voice.rw_countdown == 0 {
                voice.rw_target = self.rng.next_bipolar();
                voice.rw_countdown = rw_period + ((v as u32) * 1973);
            } else {
                voice.rw_countdown -= 1;
            }
            voice.rw_val += rw_slew * (voice.rw_target - voice.rw_val);

            // Delay time modulation (creates micro-pitch Doppler shift)
            let mod_ms = doppler_depth * (3.6 * lfo_sin + 2.0 * voice.rw_val);
            let base_d = (VOICE_BASE_DELAY_MS[v] + mod_ms).max(1.5) * sr_ms;

            // Constant-power stereo pan orbit (`az` in [-1, +1])
            let az = (lfo_cos * 0.72 + voice.rw_val * 0.28).clamp(-1.0, 1.0) * orbit_width;
            let pan_rad = (az * 0.5 + 0.5) * FRAC_PI_2;
            let (pan_r, pan_l) = pan_rad.sin_cos();

            // Binaural ITD micro-delay: earlier at nearer ear, later at farther ear
            let itd_half = 0.5 * itd_samps * az;
            let d_l = (base_d + itd_half).clamp(2.0, max_delay);
            let d_r = (base_d - itd_half).clamp(2.0, max_delay);

            // Alternate primary stereo source per voice while keeping stereo cohesion
            let (tap_l, tap_r) = if (v & 1) == 0 {
                (self.delay_l.read_hermite(d_l), self.delay_l.read_hermite(d_r))
            } else {
                (self.delay_r.read_hermite(d_l), self.delay_r.read_hermite(d_r))
            };

            acc_l += tap_l * pan_l;
            acc_r += tap_r * pan_r;
        }

        // Energy-preserving normalization across 2..8 voices
        let norm = 1.0 / (num_voices as f32).sqrt();
        let wet_l = acc_l * norm;
        let wet_r = acc_r * norm;
        self.last_wet_l = wet_l;
        self.last_wet_r = wet_r;
        (wet_l, wet_r)
    }

    /// Mode 1: Quadrature Allpass Hilbert Single-Sideband Stereo Frequency Shifter.
    #[inline]
    fn process_hilbert_shift(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let sr_f64 = sr as f64;
        let sr_ms = sr * 0.001;

        let base_shift_hz = self.smooth[SwarmParam::FreqShiftHz as usize];
        let mirror = self.smooth[SwarmParam::StereoShiftMirror as usize] >= 0.5;
        let rate_hz = self.smooth[SwarmParam::SwirlRateHz as usize];
        let doppler_depth = self.smooth[SwarmParam::DopplerDepth as usize];
        let feedback = self.smooth[SwarmParam::Feedback as usize] * 0.72;
        let itd_samps = self.smooth[SwarmParam::BinauralItdMs as usize] * sr_ms;

        // Optional slow swirl modulation of shift frequency when Doppler Depth > 0
        self.orbit_phase += rate_hz / sr;
        if self.orbit_phase >= 1.0 {
            self.orbit_phase -= 1.0;
        }
        let wobble_hz = doppler_depth * 1.25 * (self.orbit_phase * TAU).sin();
        let shift_l_hz = (base_shift_hz + wobble_hz) as f64;
        let shift_r_hz = if mirror { -shift_l_hz } else { shift_l_hz };

        // Damped short-delay feedback for barberpole spiral echoes
        let fb_delay_samps = (12.0 * sr_ms).clamp(4.0, (SWARM_BUF_LEN - 6) as f32);
        let fb_tap_l = self.delay_l.read_hermite(fb_delay_samps);
        let fb_tap_r = self.delay_r.read_hermite(fb_delay_samps);

        let fb_l = self.fb_damp_l.process(fb_tap_l, 7_500.0, 0.7071, SvfMode::Lp12, sr);
        let fb_r = self.fb_damp_r.process(fb_tap_r, 7_500.0, 0.7071, SvfMode::Lp12, sr);

        let drv_l = soft_limit(in_l + feedback * fb_l);
        let drv_r = soft_limit(in_r + feedback * fb_r);

        // Quadrature Hilbert analytic pairs
        let (il, ql) = self.hilbert_l.process(drv_l);
        let (ir, qr) = self.hilbert_r.process(drv_r);

        let (sin_l, cos_l) = self.shift_phase_l.sin_cos();
        let (sin_r, cos_r) = self.shift_phase_r.sin_cos();

        let shifted_l = (il as f64 * cos_l + ql as f64 * sin_l) as f32;
        let shifted_r = (ir as f64 * cos_r + qr as f64 * sin_r) as f32;

        // Advance carrier phases in f64 with wraparound to preserve precision indefinitely
        let tau_f64 = core::f64::consts::TAU;
        self.shift_phase_l += tau_f64 * shift_l_hz / sr_f64;
        self.shift_phase_r += tau_f64 * shift_r_hz / sr_f64;
        if self.shift_phase_l >= tau_f64 {
            self.shift_phase_l -= tau_f64;
        } else if self.shift_phase_l <= -tau_f64 {
            self.shift_phase_l += tau_f64;
        }
        if self.shift_phase_r >= tau_f64 {
            self.shift_phase_r -= tau_f64;
        } else if self.shift_phase_r <= -tau_f64 {
            self.shift_phase_r += tau_f64;
        }

        self.delay_l.push(soft_limit(shifted_l));
        self.delay_r.push(soft_limit(shifted_r));

        // Optional subtle binaural ITD micro-offset on R when ITD > 0
        let out_l = shifted_l;
        let out_r = if itd_samps > 0.05 {
            self.delay_r.read_hermite(2.0 + itd_samps)
        } else {
            shifted_r
        };

        self.hilbert_fb_l = out_l;
        self.hilbert_fb_r = out_r;
        (out_l, out_r)
    }

    /// Mode 2: Dynamic Stereo Orbit — Envelope-Driven Transient Widener, Constant-Power
    /// Auto-Panner, and Reverse-Dynamic Tail Swell.
    #[inline]
    fn process_dynamic_orbit(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let sr_ms = sr * 0.001;
        let inv_sr = 1.0 / sr;

        let rate_hz = self.smooth[SwarmParam::SwirlRateHz as usize];
        let doppler_depth = self.smooth[SwarmParam::DopplerDepth as usize];
        let orbit_width = self.smooth[SwarmParam::OrbitWidth as usize];
        let itd_ms = self.smooth[SwarmParam::BinauralItdMs as usize];
        let mid_gain = self.smooth[SwarmParam::MidGain as usize];
        let side_width = self.smooth[SwarmParam::SideWidth as usize];
        let dyn_widen = self.smooth[SwarmParam::DynamicWiden as usize];
        let reverse = self.smooth[SwarmParam::ReverseDynamic as usize] >= 0.5;
        let feedback = self.smooth[SwarmParam::Feedback as usize] * 0.65;

        // Dual fast/slow L/R envelope followers (sample-rate-invariant time constants)
        let atk_fast = 1.0 - (-1.0 / (0.002 * sr)).exp();
        let rel_fast = 1.0 - (-1.0 / (0.060 * sr)).exp();
        let atk_slow = 1.0 - (-1.0 / (0.035 * sr)).exp();
        let rel_slow = 1.0 - (-1.0 / (0.220 * sr)).exp();

        let al = in_l.abs();
        let ar = in_r.abs();
        self.env_fast_l += if al > self.env_fast_l { atk_fast } else { rel_fast } * (al - self.env_fast_l);
        self.env_fast_r += if ar > self.env_fast_r { atk_fast } else { rel_fast } * (ar - self.env_fast_r);
        self.env_slow_l += if al > self.env_slow_l { atk_slow } else { rel_slow } * (al - self.env_slow_l);
        self.env_slow_r += if ar > self.env_slow_r { atk_slow } else { rel_slow } * (ar - self.env_slow_r);

        let fast = (0.5 * (self.env_fast_l + self.env_fast_r) * 2.2).clamp(0.0, 1.0);
        let slow = (0.5 * (self.env_slow_l + self.env_slow_r) * 2.2).clamp(0.0, 1.0);
        let transient = (fast - slow).clamp(0.0, 1.0);

        // Advance constant-power orbit LFO
        self.orbit_phase += rate_hz * inv_sr;
        if self.orbit_phase >= 1.0 {
            self.orbit_phase -= 1.0;
        }
        let (lfo_sin, lfo_cos) = (self.orbit_phase * TAU).sin_cos();

        // Feed stereo delay lines for modulated Haas spread & orbiting echo tail
        let fb_l = self.fb_damp_l.process(self.last_wet_r, 6_000.0, 0.7071, SvfMode::Lp12, sr);
        let fb_r = self.fb_damp_r.process(self.last_wet_l, 6_000.0, 0.7071, SvfMode::Lp12, sr);
        self.delay_l.push(soft_limit(in_l + feedback * fb_l));
        self.delay_r.push(soft_limit(in_r + feedback * fb_r));

        // Dynamic width modulation: normal widens on transients, reverse narrows on transients & swells tails
        let dyn_mod = if reverse {
            // Narrow on loud attacks, bloom wide on quieter tails
            let tail_bloom = (1.0 - fast).clamp(0.0, 1.0);
            (side_width * (1.0 - 0.75 * dyn_widen * fast) + 0.95 * dyn_widen * tail_bloom).clamp(0.0, 2.5)
        } else {
            // Widen aggressively on transients & energy peaks
            (side_width + dyn_widen * (1.45 * transient + 0.55 * fast)).clamp(0.0, 2.5)
        };

        // Modulated Haas / micro-delay spread for lush stereo tail bloom
        let spread_ms = 2.0 + itd_ms * 10.0 + doppler_depth * (3.5 + 2.5 * lfo_cos);
        let d_l = (spread_ms * sr_ms).clamp(2.0, (SWARM_BUF_LEN - 6) as f32);
        let d_r = ((spread_ms + 3.7 + itd_ms * 4.0) * sr_ms).clamp(2.0, (SWARM_BUF_LEN - 6) as f32);
        let tap_l = self.delay_l.read_hermite(d_l);
        let tap_r = self.delay_r.read_hermite(d_r);

        // Blend direct + modulated taps into Mid/Side before dynamic width & constant-power orbit
        let src_l = 0.65 * in_l + 0.35 * tap_l;
        let src_r = 0.65 * in_r + 0.35 * tap_r;
        let mid = 0.5 * (src_l + src_r) * mid_gain;
        let side = 0.5 * (src_l - src_r) * dyn_mod
            + 0.22 * (tap_l - tap_r) * (dyn_widen * if reverse { 1.0 - fast } else { fast });

        let wid_l = mid + side;
        let wid_r = mid - side;

        // Constant-power L<->R stereo auto-panner orbit
        let pan = (lfo_sin * orbit_width).clamp(-1.0, 1.0);
        let pan_rad = (pan * 0.5 + 0.5) * FRAC_PI_2;
        let (gain_r, gain_l) = pan_rad.sin_cos();
        // Multiply by sqrt(2) so center pan (pan = 0) has unity gain (cos(pi/4)*sqrt(2) = 1.0)
        let norm_l = gain_l * core::f32::consts::SQRT_2;
        let norm_r = gain_r * core::f32::consts::SQRT_2;

        let wet_l = wid_l * norm_l;
        let wet_r = wid_r * norm_r;
        self.last_wet_l = wet_l;
        self.last_wet_r = wet_r;
        (wet_l, wet_r)
    }

    /// Mode 3: Precision LR4 Mid/Side Spatial Sculptor with Side Haas Spread & Side Swirl.
    #[inline]
    fn process_mid_side_sculpt(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let sr_ms = sr * 0.001;
        let inv_sr = 1.0 / sr;

        let mono_bass_hz = self.smooth[SwarmParam::MonoBassHz as usize];
        let mid_gain = self.smooth[SwarmParam::MidGain as usize];
        let side_width = self.smooth[SwarmParam::SideWidth as usize];
        let rate_hz = self.smooth[SwarmParam::SwirlRateHz as usize];
        let doppler_depth = self.smooth[SwarmParam::DopplerDepth as usize];
        let orbit_width = self.smooth[SwarmParam::OrbitWidth as usize];
        let itd_ms = self.smooth[SwarmParam::BinauralItdMs as usize];
        let shift_hz = self.smooth[SwarmParam::FreqShiftHz as usize];
        let feedback = self.smooth[SwarmParam::Feedback as usize] * 0.65;

        // Precision LR4 2-way bass crossover
        let (low_l, high_l) = self.ms_xover_l.split(in_l, mono_bass_hz, sr);
        let (low_r, high_r) = self.ms_xover_r.split(in_r, mono_bass_hz, sr);
        let low_mono = 0.5 * (low_l + low_r) * mid_gain;

        // Encode high band to Mid/Side
        let mid = 0.5 * (high_l + high_r);
        let side = 0.5 * (high_l - high_r);

        // Advance side-swirl LFO
        self.orbit_phase += rate_hz * inv_sr;
        if self.orbit_phase >= 1.0 {
            self.orbit_phase -= 1.0;
        }
        let (lfo_sin, lfo_cos) = (self.orbit_phase * TAU).sin_cos();

        // Push Mid into delay_l (for decorrelated side synthesis) and Side into delay_r (for Haas spread)
        let fb_s = self.fb_damp_r.process(self.last_wet_r, 7_200.0, 0.7071, SvfMode::Lp12, sr);
        self.delay_l.push(soft_limit(mid));
        self.delay_r.push(soft_limit(side + feedback * fb_s));

        // Modulated Side Haas micro-delay spread + decorrelated pseudo-stereo side enrichment
        let haas_ms = 0.8 + itd_ms * 14.0 + doppler_depth * (3.2 + 2.4 * lfo_sin);
        let d_side = (haas_ms * sr_ms).clamp(2.0, (SWARM_BUF_LEN - 6) as f32);
        let d_decorr = ((haas_ms + 6.5 + 2.0 * lfo_cos) * sr_ms).clamp(2.0, (SWARM_BUF_LEN - 6) as f32);

        let side_delayed = self.delay_r.read_hermite(d_side);
        let mid_decorr = self.delay_l.read_hermite(d_decorr);

        // Optional gentle Hilbert frequency swirl on the Side band
        let side_combined = 0.65 * side + 0.35 * side_delayed + 0.18 * orbit_width * mid_decorr;
        let side_swirled = if shift_hz.abs() > 0.05 {
            let (is, qs) = self.ms_side_hilbert.process(side_combined);
            let (ss, cs) = self.ms_side_phase.sin_cos();
            let tau_f64 = core::f64::consts::TAU;
            self.ms_side_phase += tau_f64 * (shift_hz as f64) / (sr as f64);
            if self.ms_side_phase >= tau_f64 {
                self.ms_side_phase -= tau_f64;
            } else if self.ms_side_phase <= -tau_f64 {
                self.ms_side_phase += tau_f64;
            }
            (is as f64 * cs + qs as f64 * ss) as f32
        } else {
            side_combined * (1.0 + 0.15 * doppler_depth * lfo_cos)
        };

        let mid_out = mid * mid_gain;
        let side_out = side_swirled * side_width;
        self.last_wet_r = side_swirled;

        let wet_l = low_mono + mid_out + side_out;
        let wet_r = low_mono + mid_out - side_out;
        (wet_l, wet_r)
    }
}

impl SympEffect for SympSwarm {
    fn effect_id(&self) -> &'static str {
        SWARM_EFFECT_ID
    }

    fn display_name(&self) -> &'static str {
        SWARM_DISPLAY_NAME
    }

    fn category(&self) -> &'static str {
        SWARM_CATEGORY
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SWARM_PARAMS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SWARM_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SWARM_PARAM_COUNT {
            let clean = if value.is_finite() {
                SWARM_PARAMS[idx].clamp(value)
            } else {
                SWARM_PARAMS[idx].default
            };
            self.params[idx] = clean;
            if SWARM_PARAMS[idx].is_stepped {
                self.smooth[idx] = clean;
            }
        }
    }

    fn preset_count(&self) -> usize {
        SWARM_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(SWARM_PRESET_COUNT - 1);
        let p = &SWARM_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(SWARM_PRESET_COUNT - 1);
        let p = &SWARM_PRESETS[idx];
        for i in 0..SWARM_PARAM_COUNT {
            self.params[i] = SWARM_PARAMS[i].clamp(p.params[i]);
        }
        self.snap_smoothers();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let clean_sr = if sr.is_finite() {
            sr.clamp(8_000.0, 384_000.0)
        } else {
            48_000.0
        };
        self.sample_rate = clean_sr;
        self.smooth_coeff = Self::calc_smooth_coeff(clean_sr);
        self.dc_l.set_sample_rate(clean_sr, 12.0);
        self.dc_r.set_sample_rate(clean_sr, 12.0);
    }

    fn reset(&mut self) {
        self.delay_l.clear();
        self.delay_r.clear();
        self.voices = Self::initial_voices();
        self.rng = DetRng::new(SWARM_RNG_SEED);

        self.hilbert_l.clear();
        self.hilbert_r.clear();
        self.shift_phase_l = 0.0;
        self.shift_phase_r = 0.0;
        self.hilbert_fb_l = 0.0;
        self.hilbert_fb_r = 0.0;

        self.env_fast_l = 0.0;
        self.env_fast_r = 0.0;
        self.env_slow_l = 0.0;
        self.env_slow_r = 0.0;
        self.orbit_phase = 0.0;

        self.ms_xover_l.clear();
        self.ms_xover_r.clear();
        self.ms_side_hilbert.clear();
        self.ms_side_phase = 0.0;

        self.fb_damp_l.clear();
        self.fb_damp_r.clear();

        self.out_xover_l.clear();
        self.out_xover_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();

        self.last_wet_l = 0.0;
        self.last_wet_r = 0.0;
        self.denormal_flip = 1e-24;
        self.snap_smoothers();
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let mode = self.mode();
        let sr = self.sample_rate;

        for i in 0..frames {
            self.step_smoothers();
            self.denormal_flip = -self.denormal_flip;

            let dry_l = if l[i].is_finite() { l[i] } else { 0.0 } + self.denormal_flip;
            let dry_r = if r[i].is_finite() { r[i] } else { 0.0 } + self.denormal_flip;

            let (mut wet_l, mut wet_r) = match mode {
                SwarmMode::DopplerSwarm => self.process_doppler_swarm(dry_l, dry_r),
                SwarmMode::HilbertFreqShift => self.process_hilbert_shift(dry_l, dry_r),
                SwarmMode::DynamicStereoOrbit => self.process_dynamic_orbit(dry_l, dry_r),
                SwarmMode::MidSideSculpt => self.process_mid_side_sculpt(dry_l, dry_r),
            };

            // Apply Mid/Side balance trim in Swarm & Hilbert modes so all 16 knobs remain active
            if matches!(mode, SwarmMode::DopplerSwarm | SwarmMode::HilbertFreqShift) {
                let mid_g = self.smooth[SwarmParam::MidGain as usize];
                let side_w = self.smooth[SwarmParam::SideWidth as usize];
                let m = 0.5 * (wet_l + wet_r) * mid_g;
                let s = 0.5 * (wet_l - wet_r) * side_w;
                wet_l = m + s;
                wet_r = m - s;
            }

            // Wet/Dry blend
            let mix = self.smooth[SwarmParam::WetDryMix as usize];
            let blended_l = dry_l * (1.0 - mix) + wet_l * mix;
            let blended_r = dry_r * (1.0 - mix) + wet_r * mix;

            // Universal precision LR4 mono-bass anchor below `mono_bass_hz`
            let mono_bass_hz = self.smooth[SwarmParam::MonoBassHz as usize];
            let (low_l, high_l) = self.out_xover_l.split(blended_l, mono_bass_hz, sr);
            let (low_r, high_r) = self.out_xover_r.split(blended_r, mono_bass_hz, sr);
            let low_mono = 0.5 * (low_l + low_r);

            let anchored_l = self.dc_l.process(low_mono + high_l);
            let anchored_r = self.dc_r.process(low_mono + high_r);

            let out_gain = self.smooth[SwarmParam::OutputGain as usize];
            l[i] = soft_limit(anchored_l * out_gain);
            r[i] = soft_limit(anchored_r * out_gain);
        }
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec::Vec, vec};
    use super::*;

    fn generate_test_chord(frames: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0_f32; frames];
        let mut r = vec![0.0_f32; frames];
        for n in 0..frames {
            let t = n as f32 / sr;
            let env = (1.0 - (-t * 40.0).exp()) * (-t * 1.2).exp();
            let s1 = (TAU * 220.0 * t).sin();
            let s2 = (TAU * 329.63 * t).sin();
            let s3 = (TAU * 440.0 * t).sin();
            let s4 = (TAU * 659.25 * t).sin();
            l[n] = 0.20 * env * (s1 + 0.8 * s2 + 0.6 * s3);
            r[n] = 0.20 * env * (s1 + 0.6 * s2 + 0.8 * s4);
        }
        (l, r)
    }

    #[test]
    fn all_16_params_round_trip() {
        let mut fx = SympSwarm::new(48_000.0);
        assert_eq!(fx.effect_id(), "org.symp.fx.swarm");
        assert_eq!(fx.display_name(), "SYMP Swarm");
        assert_eq!(fx.category(), "Spatial");
        let specs = fx.param_specs();
        assert_eq!(specs.len(), 16);

        for spec in specs {
            // Test min, max, mid, and out-of-range clamping
            fx.set_param(spec.id, spec.min - 100.0);
            assert!((fx.get_param(spec.id) - spec.min).abs() < 1e-5, "min clamp failed for {}", spec.name);

            fx.set_param(spec.id, spec.max + 100.0);
            assert!((fx.get_param(spec.id) - spec.max).abs() < 1e-5, "max clamp failed for {}", spec.name);

            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            fx.set_param(spec.id, mid);
            assert!((fx.get_param(spec.id) - mid).abs() < 1e-5, "mid round-trip failed for {}", spec.name);

            // NaN safety
            fx.set_param(spec.id, f32::NAN);
            assert!((fx.get_param(spec.id) - spec.default).abs() < 1e-5, "NaN fallback failed for {}", spec.name);
        }
    }

    #[test]
    fn all_10_presets_finite_bounded_audible_48k_and_96k() {
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let mut fx = SympSwarm::new(sr);
            assert_eq!(fx.preset_count(), 10);
            let frames = (sr * 0.25) as usize;

            for idx in 0..fx.preset_count() {
                let meta = fx.preset_meta(idx);
                assert_eq!(meta.index, idx);
                assert!(!meta.name.is_empty());

                fx.load_preset(idx);
                fx.reset();
                let (mut l, mut r) = generate_test_chord(frames, sr);
                fx.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy_l = 0.0_f64;
                let mut energy_r = 0.0_f64;
                for n in 0..frames {
                    assert!(l[n].is_finite(), "Non-finite L in preset {} @ {}", meta.name, sr);
                    assert!(r[n].is_finite(), "Non-finite R in preset {} @ {}", meta.name, sr);
                    peak = peak.max(l[n].abs()).max(r[n].abs());
                    energy_l += (l[n] as f64) * (l[n] as f64);
                    energy_r += (r[n] as f64) * (r[n] as f64);
                }
                let rms_l = (energy_l / frames as f64).sqrt();
                let rms_r = (energy_r / frames as f64).sqrt();

                assert!(peak <= 1.0, "Peak exceeded 1.0 ({}) in preset {} @ {}", peak, meta.name, sr);
                assert!(rms_l > 1e-3, "Silent L ({}) in preset {} @ {}", rms_l, meta.name, sr);
                assert!(rms_r > 1e-3, "Silent R ({}) in preset {} @ {}", rms_r, meta.name, sr);
            }
        }
    }

    #[test]
    fn mono_bass_anchor_collapses_low_freq_stereo_difference() {
        let sr = 48_000.0_f32;
        let frames = 9600; // 200 ms
        let mut fx = SympSwarm::new(sr);
        fx.load_preset(7); // Mono-Safe Super Wide (MidSideSculpt)
        fx.set_param(SwarmParam::MonoBassHz as u32, 200.0);
        fx.set_param(SwarmParam::SideWidth as u32, 1.8);
        fx.set_param(SwarmParam::WetDryMix as u32, 1.0);
        fx.reset();

        // Feed a 55 Hz sine wave hard-panned to Left (huge L-R difference at input!)
        let mut l = vec![0.0_f32; frames];
        let mut r = vec![0.0_f32; frames];
        for n in 0..frames {
            let t = n as f32 / sr;
            l[n] = 0.5 * (TAU * 55.0 * t).sin();
            r[n] = 0.0;
        }
        fx.process_stereo(&mut l, &mut r);

        // Measure steady-state (second half) L-R difference vs mono sum
        let start = frames / 2;
        let mut diff_energy = 0.0_f64;
        let mut sum_energy = 0.0_f64;
        for n in start..frames {
            let diff = (l[n] - r[n]) as f64;
            let sum = (l[n] + r[n]) as f64;
            diff_energy += diff * diff;
            sum_energy += sum * sum;
        }
        let diff_rms = (diff_energy / (frames - start) as f64).sqrt();
        let sum_rms = (sum_energy / (frames - start) as f64).sqrt();

        assert!(sum_rms > 0.1, "Bass mono sum unexpectedly attenuated: {}", sum_rms);
        assert!(
            diff_rms < sum_rms * 0.05,
            "Low-frequency L-R difference too high: diff_rms={} vs sum_rms={}",
            diff_rms,
            sum_rms
        );
    }

    #[test]
    fn hilbert_frequency_shifter_shifts_440hz_cleanly() {
        let sr = 48_000.0_f32;
        let frames = 24_000; // 0.5 s for crisp 2 Hz DFT resolution
        let mut fx = SympSwarm::new(sr);
        fx.set_param(SwarmParam::Mode as u32, SwarmMode::HilbertFreqShift as u32 as f32);
        fx.set_param(SwarmParam::FreqShiftHz as u32, 20.0); // +20 Hz on L (460 Hz), -20 Hz on R (420 Hz)
        fx.set_param(SwarmParam::StereoShiftMirror as u32, 1.0);
        fx.set_param(SwarmParam::DopplerDepth as u32, 0.0);
        fx.set_param(SwarmParam::BinauralItdMs as u32, 0.0);
        fx.set_param(SwarmParam::MonoBassHz as u32, 60.0);
        fx.set_param(SwarmParam::MidGain as u32, 1.0);
        fx.set_param(SwarmParam::SideWidth as u32, 1.0);
        fx.set_param(SwarmParam::Feedback as u32, 0.0);
        fx.set_param(SwarmParam::WetDryMix as u32, 1.0);
        fx.set_param(SwarmParam::OutputGain as u32, 1.0);
        fx.reset();

        let mut l = vec![0.0_f32; frames];
        let mut r = vec![0.0_f32; frames];
        for n in 0..frames {
            let x = 0.5 * (TAU * 440.0 * n as f32 / sr).sin();
            l[n] = x;
            r[n] = x;
        }
        fx.process_stereo(&mut l, &mut r);

        for n in 0..frames {
            assert!(l[n].is_finite() && l[n].abs() <= 1.0);
            assert!(r[n].is_finite() && r[n].abs() <= 1.0);
        }

        // Single-bin DFT on second half (0.25 s = 12,000 samples)
        let seg_l = &l[frames / 2..];
        let seg_r = &r[frames / 2..];
        let dft_mag = |seg: &[f32], freq_hz: f32| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (k, &x) in seg.iter().enumerate() {
                let ph = core::f64::consts::TAU * (freq_hz as f64) * (k as f64) / (sr as f64);
                re += (x as f64) * ph.cos();
                im += (x as f64) * ph.sin();
            }
            re.hypot(im) / (seg.len() as f64 * 0.5)
        };

        let l_460 = dft_mag(seg_l, 460.0);
        let l_420 = dft_mag(seg_l, 420.0);
        let r_420 = dft_mag(seg_r, 420.0);
        let r_460 = dft_mag(seg_r, 460.0);

        // Left must shift cleanly UP to 460 Hz with strong rejection of 420 Hz image
        assert!(l_460 > 0.35, "Expected strong 460 Hz shifted tone on L, got {}", l_460);
        assert!(l_460 > l_420 * 25.0, "Weak L image rejection: 460={} vs 420={}", l_460, l_420);

        // Right must shift cleanly DOWN to 420 Hz with strong rejection of 460 Hz image
        assert!(r_420 > 0.35, "Expected strong 420 Hz shifted tone on R, got {}", r_420);
        assert!(r_420 > r_460 * 25.0, "Weak R image rejection: 420={} vs 460={}", r_420, r_460);
    }

    #[test]
    fn bit_deterministic_across_replays_and_reset() {
        let sr = 48_000.0_f32;
        let frames = 4096;
        let (in_l, in_r) = generate_test_chord(frames, sr);

        for preset_idx in [0usize, 2, 4, 7] {
            let mut fx_a = SympSwarm::new(sr);
            fx_a.load_preset(preset_idx);
            fx_a.reset();

            let mut la1 = in_l.clone();
            let mut ra1 = in_r.clone();
            fx_a.process_stereo(&mut la1, &mut ra1);

            // Reset same instance and replay
            fx_a.reset();
            let mut la2 = in_l.clone();
            let mut ra2 = in_r.clone();
            fx_a.process_stereo(&mut la2, &mut ra2);

            // Fresh instance replay
            let mut fx_b = SympSwarm::new(sr);
            fx_b.load_preset(preset_idx);
            fx_b.reset();
            let mut lb = in_l.clone();
            let mut rb = in_r.clone();
            fx_b.process_stereo(&mut lb, &mut rb);

            for n in 0..frames {
                assert_eq!(la1[n].to_bits(), la2[n].to_bits(), "Reset drift L at {} preset {}", n, preset_idx);
                assert_eq!(ra1[n].to_bits(), ra2[n].to_bits(), "Reset drift R at {} preset {}", n, preset_idx);
                assert_eq!(la1[n].to_bits(), lb[n].to_bits(), "Instance drift L at {} preset {}", n, preset_idx);
                assert_eq!(ra1[n].to_bits(), rb[n].to_bits(), "Instance drift R at {} preset {}", n, preset_idx);
            }
        }
    }

    #[test]
    fn zero_forbidden_trademarks() {
        let forbidden = [
            "talking heads",
            "bode",
            "eventide",
            "valhalla",
            "waves",
            "izotope",
            "flux",
        ];
        let fx = SympSwarm::new(48_000.0);
        let check = |s: &str| {
            let low = s.to_ascii_lowercase();
            for bad in &forbidden {
                assert!(!low.contains(bad), "Forbidden trademark '{}' found in '{}'", bad, s);
            }
        };

        check(fx.effect_id());
        check(fx.display_name());
        check(fx.category());
        for spec in fx.param_specs() {
            check(spec.name);
            check(spec.group);
            check(spec.unit);
        }
        for i in 0..fx.preset_count() {
            let m = fx.preset_meta(i);
            check(m.name);
            check(m.category);
            check(m.author);
        }
    }
}
