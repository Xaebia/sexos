//! Clean-room, zero-dependency, pure-Rust Free-Reed Physical Modeling Engine.
//!
//! Models four distinct free-reed instruments based on published free-reed
//! aeroacoustics (Millot & Baumann 2007; Fletcher & Rossing):
//! - `FreeReedKind::Accordion`: Concert accordion with 4-rank `LMMH` musette chorus
//! - `FreeReedKind::Bandoneon`: Argentine tango bandoneon with dry, nasal zinc-plate bite
//! - `FreeReedKind::Harmonica`: Blues/chromatic harmonica with cup-hand wah and breathy air
//! - `FreeReedKind::ReedOrgan`: Vintage harmonium / pump reed organ with warm cabinet formants
//!
//! Physics architecture:
//! - 12-voice polyphony with up to 4 clamped-free steel/brass/zinc reed tongues per voice
//! - Exact-frequency 2nd-order modal reed tongue oscillator with aeroelastic self-oscillation
//!   and pressure-dependent static deflection
//! - Nonlinear Bernoulli slit clearance flow `sqrt(|dp|) * sqrt(x^2 + h_clear^2)` generating
//!   authentic odd + even harmonic buzz that brightens with bellows pressure (`expression`)
//! - Per-model reed-box / cabinet / hand-cup resonant body formants (`Biquad` banks),
//!   bellows air-hiss turbulence, mechanical pallet/button key-click, bellows-shake modulation,
//!   5-domain deterministic `Wear`, and `StageAmbience`.

use crate::dsp::{Biquad, DcBlocker, OnePole, PinkNoise, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 12;
const MAX_RANKS: usize = 4; // L (16'), M1 (8' dry), M2 (8' wet/musette), H (4')
const CTRL_INTERVAL: u32 = 32;

/// The four free-reed instrument models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeReedKind {
    /// Concert accordion with 4-rank LMMH musette chorus.
    Accordion,
    /// Argentine tango bandoneon with dry, biting, nasal zinc-plate character.
    Bandoneon,
    /// Blues / chromatic harmonica with cup-hand wah formant and breathy air hiss.
    Harmonica,
    /// Vintage harmonium / pump reed organ with warm wooden cabinet formants.
    ReedOrgan,
}

impl FreeReedKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Accordion => "accordion",
            Self::Bandoneon => "bandoneon",
            Self::Harmonica => "harmonica",
            Self::ReedOrgan => "reed_organ",
        }
    }

    fn spec(self) -> FreeReedSpec {
        match self {
            Self::Accordion => FreeReedSpec {
                // Calibrated to CC0 FreePats Button Accordion HN (B3-G5):
                // Warm spruce chest (~490 Hz), cassotto reed-block scoop (~950 Hz),
                // balanced grille presence (~1850 Hz, ~5200 Hz), natural top end.
                formants: [
                    (490.0, 1.30, 8.0),
                    (950.0, 1.50, -5.0),
                    (1850.0, 1.20, 2.5),
                    (5200.0, 1.40, 3.2),
                ],
                hi_shelf_hz: 6200.0,
                hi_shelf_db: -1.5,
                lp_base_hz: 15800.0,
                hp_hz: 85.0,
                reed_q: 38.0,
                slit_clear: 0.072,
                even_slit_ratio: 1.95,
                lin_mix: 0.00,
                odd_sat_mix: 0.40,
                even_asym_mix: 0.76,
                flow_deriv_mix: 0.68,
                musette_max_cents: 36.0,
                default_musette: 0.72, // ~26 cents concert/Hohner musette (5-7 Hz beating)
                default_register: 0.62, // MM musette
                default_brightness: 0.70,
                default_hand_wah: 0.55,
                default_air_noise: 0.015,
                default_key_click: 0.09,
                default_stiffness: 0.52,
                default_attack: 0.28,
                default_room: 0.18,
                wah_range_hz: (580.0, 2600.0),
                wah_q: 1.35,
                wah_gain_db: 1.4,
                click_hz: 1250.0,
                air_bp_hz: 1850.0,
                attack_ms_range: (14.0, 175.0),
                release_ms: 46.0,
                init_valve: 0.14,
                init_kick: 0.18,
                env_shape_exp: 1.0,
                sway_hz: 1.15,
                sway_depth: 0.015,
                pressure_pitch_pull_cents: 4.0,
                stereo_width: 0.40,
                output_gain: 0.66,
            },
            Self::Bandoneon => FreeReedSpec {
                // Calibrated to CC0 Vienna button/bandoneon reed:
                // Strong H1/H3 fundamental core, dry nasal focus (~1.25 kHz), mid scoop (~2.8 kHz),
                // distinctive zinc-plate sheen peak (~5.4 kHz), smooth extended top end.
                formants: [
                    (530.0, 1.15, 1.6),
                    (1250.0, 0.95, 4.8),
                    (2800.0, 1.45, -3.5),
                    (5400.0, 2.35, 11.2),
                ],
                hi_shelf_hz: 7400.0,
                hi_shelf_db: -4.2,
                lp_base_hz: 15500.0,
                hp_hz: 58.0,
                reed_q: 44.0,
                slit_clear: 0.118,
                even_slit_ratio: 1.25,
                lin_mix: 0.28,
                odd_sat_mix: 0.30,
                even_asym_mix: 0.36,
                flow_deriv_mix: 0.58,
                musette_max_cents: 24.0,
                default_musette: 0.62, // ~15 cents dry double-reed shimmer (~4.8-5.1 Hz)
                default_register: 0.55, // dry MM double-reed
                default_brightness: 0.70,
                default_hand_wah: 0.55,
                default_air_noise: 0.055,
                default_key_click: 0.03,
                default_stiffness: 0.60,
                default_attack: 0.58,
                default_room: 0.16,
                wah_range_hz: (660.0, 2650.0),
                wah_q: 1.5,
                wah_gain_db: 1.2,
                click_hz: 1750.0,
                air_bp_hz: 2350.0,
                attack_ms_range: (12.0, 185.0),
                release_ms: 52.0,
                init_valve: 0.08,
                init_kick: 0.08,
                env_shape_exp: 2.05,
                sway_hz: 1.25,
                sway_depth: 0.018,
                pressure_pitch_pull_cents: 5.5,
                stereo_width: 0.32,
                output_gain: 0.68,
            },
            Self::Harmonica => FreeReedSpec {
                // Calibrated to CC0 VCSL Hohner Super 64 Chromatic Harmonica:
                // Strong H1 fundamental, subdued H2, bright brass cover-plate shimmer (2.2-12 kHz),
                // organic breathy air, expressive hand wah.
                formants: [
                    (700.0, 0.85, 0.6),
                    (1500.0, 1.50, -3.5),
                    (2250.0, 0.85, 4.0),
                    (7200.0, 1.40, 3.6),
                ],
                hi_shelf_hz: 8200.0,
                hi_shelf_db: -0.5,
                lp_base_hz: 13800.0,
                hp_hz: 140.0,
                reed_q: 34.0,
                slit_clear: 0.098,
                even_slit_ratio: 0.74,
                lin_mix: 0.22,
                odd_sat_mix: 0.42,
                even_asym_mix: 0.50,
                flow_deriv_mix: 0.56,
                musette_max_cents: 18.0,
                default_musette: 0.0,
                default_register: 0.35, // single M reed
                default_brightness: 0.74,
                default_hand_wah: 0.58,
                default_air_noise: 0.30,
                default_key_click: 0.04,
                default_stiffness: 0.48,
                default_attack: 0.32,
                default_room: 0.18,
                wah_range_hz: (480.0, 2850.0),
                wah_q: 2.0,
                wah_gain_db: 2.2,
                click_hz: 2200.0,
                air_bp_hz: 3100.0,
                attack_ms_range: (12.0, 165.0),
                release_ms: 46.0,
                init_valve: 0.08,
                init_kick: 0.14,
                env_shape_exp: 1.0,
                sway_hz: 1.20,
                sway_depth: 0.028,
                pressure_pitch_pull_cents: 16.0, // blues draw/blow bendability
                stereo_width: 0.20,
                output_gain: 0.74,
            },
            Self::ReedOrgan => FreeReedSpec {
                // Calibrated to CC0 cabled_mess Harmonium (pump reed organ):
                // 8' + 4' octave stop voicing, rich nasal wooden cabinet formants (780-2500 Hz),
                // clean lows (no sub-octave mud), steep wooden cabinet rolloff above 6 kHz.
                formants: [
                    (360.0, 1.30, -4.8),
                    (780.0, 1.30, 4.2),
                    (2350.0, 0.95, 8.2),
                    (4600.0, 1.40, 1.5),
                ],
                hi_shelf_hz: 6200.0,
                hi_shelf_db: -9.5,
                lp_base_hz: 7600.0,
                hp_hz: 95.0,
                reed_q: 46.0,
                slit_clear: 0.135,
                even_slit_ratio: 0.92,
                lin_mix: 0.02,
                odd_sat_mix: 0.42,
                even_asym_mix: 0.52,
                flow_deriv_mix: 0.62,
                musette_max_cents: 16.0,
                default_musette: 0.14,
                default_register: 0.55, // 8' + 4' harmonium stop (no 16' mud)
                default_brightness: 0.68,
                default_hand_wah: 0.52,
                default_air_noise: 0.032,
                default_key_click: 0.05,
                default_stiffness: 0.46,
                default_attack: 0.42,
                default_room: 0.20,
                wah_range_hz: (420.0, 2100.0),
                wah_q: 1.2,
                wah_gain_db: 1.5,
                click_hz: 680.0,
                air_bp_hz: 1450.0,
                attack_ms_range: (18.0, 240.0),
                release_ms: 28.0,
                init_valve: 0.08,
                init_kick: 0.09,
                env_shape_exp: 1.85,
                sway_hz: 1.10,
                sway_depth: 0.025,
                pressure_pitch_pull_cents: 3.0,
                stereo_width: 0.44,
                output_gain: 0.68,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FreeReedSpec {
    formants: [(f64, f64, f64); 4],
    hi_shelf_hz: f64,
    hi_shelf_db: f64,
    lp_base_hz: f64,
    hp_hz: f64,
    reed_q: f64,
    slit_clear: f64,
    even_slit_ratio: f64,
    lin_mix: f64,
    odd_sat_mix: f64,
    even_asym_mix: f64,
    flow_deriv_mix: f64,
    musette_max_cents: f64,
    default_musette: f64,
    default_register: f64,
    default_brightness: f64,
    default_hand_wah: f64,
    default_air_noise: f64,
    default_key_click: f64,
    default_stiffness: f64,
    default_attack: f64,
    default_room: f64,
    wah_range_hz: (f64, f64),
    wah_q: f64,
    wah_gain_db: f64,
    click_hz: f64,
    air_bp_hz: f64,
    attack_ms_range: (f64, f64),
    release_ms: f64,
    init_valve: f64,
    init_kick: f64,
    env_shape_exp: f64,
    sway_hz: f64,
    sway_depth: f64,
    pressure_pitch_pull_cents: f64,
    stereo_width: f64,
    output_gain: f64,
}

/// Control indices (order matches `CONTROLS` table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Ctrl {
    Expression = 0,
    VibratoDepth = 1,
    VibratoRate = 2,
    Musette = 3,
    BellowsShake = 4,
    Register = 5,
    Brightness = 6,
    HandWah = 7,
    AirNoise = 8,
    KeyClick = 9,
    ReedStiffness = 10,
    Attack = 11,
    Room = 12,
    Volume = 13,
}

const NUM_CONTROLS: usize = 14;

static CONTROLS: [ControlSpec; NUM_CONTROLS] = [
    ControlSpec::new("expression", "Expression (Bellows)", ControlGroup::Performance, Some(11)),
    ControlSpec::new("vibrato_depth", "Vibrato Depth", ControlGroup::Performance, Some(1)),
    ControlSpec::new("vibrato_rate", "Vibrato Rate", ControlGroup::Performance, Some(76)),
    ControlSpec::new("musette", "Musette Detune", ControlGroup::Tuning, Some(20)),
    ControlSpec::new("bellows_shake", "Bellows Shake", ControlGroup::Performance, Some(21)),
    ControlSpec::new("register", "Register (L/M/MM/LMMH)", ControlGroup::Excitation, Some(22)),
    ControlSpec::new("brightness", "Brightness", ControlGroup::Resonator, Some(74)),
    ControlSpec::new("hand_wah", "Hand Wah / Shutter", ControlGroup::Resonator, Some(28)),
    ControlSpec::new("air_noise", "Bellows Air Noise", ControlGroup::Excitation, Some(27)),
    ControlSpec::new("key_click", "Pallet Key Click", ControlGroup::Mechanics, Some(31)),
    ControlSpec::new("reed_stiffness", "Reed Stiffness", ControlGroup::Excitation, Some(14)),
    ControlSpec::new("attack", "Attack / Bellows Swell", ControlGroup::Mechanics, Some(73)),
    ControlSpec::new("room", "Stage Room", ControlGroup::Space, Some(91)),
    ControlSpec::new("volume", "Volume", ControlGroup::Performance, Some(7)),
];

/// Single clamped-free reed tongue oscillator with nonlinear Bernoulli slit flow.
#[derive(Clone, Copy)]
struct ReedOsc {
    /// Reed tip displacement (normalized to resting offset).
    x: f64,
    /// Reed tip velocity (per-sample discrete state).
    v: f64,
    /// Previous Bernoulli flow sample for acoustic radiation derivative.
    prev_flow: f64,
    /// Exact symplectic stiffness coefficient `k = (2 * sin(pi * f / fs))^2`.
    k_omega: f64,
    /// Angular step `w_t = 2 * sin(pi * f / fs)`.
    w_t: f64,
    /// Mechanical damping coefficient per sample.
    damp_mech: f64,
    /// Per-reed speaking inertia (lower reeds speak slightly slower).
    inertia: f64,
    /// Smoothed local reed energy envelope.
    speak_env: f64,
}

impl ReedOsc {
    fn new() -> Self {
        Self {
            x: 0.0,
            v: 0.0,
            prev_flow: 0.0,
            k_omega: 0.0,
            w_t: 0.01,
            damp_mech: 0.0005,
            inertia: 1.0,
            speak_env: 0.0,
        }
    }

    fn reset(&mut self) {
        self.x = 0.0;
        self.v = 0.0;
        self.prev_flow = 0.0;
        self.speak_env = 0.0;
    }

    fn set_freq(&mut self, fs: f64, freq_hz: f64, q: f64) {
        let f = freq_hz.clamp(18.0, fs * 0.40);
        let w_t = 2.0 * (std::f64::consts::PI * f / fs).sin();
        self.w_t = w_t.max(1e-5);
        self.k_omega = w_t * w_t;
        self.damp_mech = (w_t / q.max(6.0)).clamp(1e-5, 0.08);
        // Bass reeds are heavier and speak slightly slower than treble reeds
        self.inertia = (260.0 / f).powf(0.18).clamp(0.65, 1.55);
    }

    /// Trigger a tiny deterministic aerodynamic perturbation so the reed starts
    /// self-oscillating organically from rest.
    fn kick(&mut self, amount: f64) {
        if self.x.abs() < 1e-4 && self.v.abs() < 1e-5 {
            self.x = amount;
            self.v = amount * self.w_t * 0.25;
        }
    }

    /// Advance the reed tongue oscillator by one sample and return acoustic flow signal.
    #[inline]
    fn tick(
        &mut self,
        pressure: f64,
        slit_clear: f64,
        even_slit_ratio: f64,
        stiffness: f64,
        lin_mix: f64,
        odd_sat_mix: f64,
        even_asym_mix: f64,
        deriv_mix: f64,
        turbulence: f64,
    ) -> f64 {
        // Target oscillation amplitude grows nonlinearly with bellows pressure
        let stiff_scale = 1.15 - 0.35 * stiffness;
        let p_eff = (pressure * stiff_scale).clamp(0.0, 1.5);
        let target_amp = if p_eff > 0.005 {
            ((p_eff - 0.005) / 0.995).powf(0.84) * 1.12
        } else {
            0.0
        };

        // Smooth speaking envelope with gentle reed-mass inertia (tracks valve smoothly)
        let env_rate = if target_amp > self.speak_env {
            (0.016 / self.inertia).clamp(0.002, 0.04)
        } else {
            0.008
        };
        self.speak_env += env_rate * (target_amp - self.speak_env);

        // Energy of the 2nd-order modal oscillator: E = x^2 + (v / w_t)^2
        let v_norm = self.v / self.w_t;
        let energy = self.x * self.x + v_norm * v_norm;
        let target_e = self.speak_env * self.speak_env;

        // Frequency-compensated aeroelastic self-oscillation:
        // operates in physical time (~8-12 ms) so bass reeds speak smoothly without a silence hole.
        let growth_k = (0.0055 / self.inertia).clamp(0.001, 0.015);
        let aero_gain = if target_e > 1e-6 {
            let err = target_e - energy;
            (growth_k * err / (target_e + 0.035)).clamp(-0.04, 0.035)
        } else {
            -self.damp_mech * 2.4
        };

        // Symplectic Euler update for exact discrete eigenfrequency
        let drive_noise = turbulence * p_eff * 0.0012 * self.w_t;
        self.v = (self.v * (1.0 + aero_gain - self.damp_mech * 0.20))
            - self.k_omega * self.x
            + drive_noise;
        self.x += self.v;

        // Hard safety clamp against any extreme transient
        if !self.x.is_finite() || !self.v.is_finite() {
            self.x = 0.0;
            self.v = 0.0;
            self.prev_flow = 0.0;
            return 0.0;
        }
        self.x = self.x.clamp(-3.0, 3.0);
        self.v = self.v.clamp(-3.0 * self.w_t, 3.0 * self.w_t);

        // Orthogonal, notch-free Bernoulli slit-clearance flow (Millot & Baumann 2007):
        // 1) Linear fundamental volume displacement `x` (pure H1)
        // 2) Symmetric plate-edge saturation `x / sqrt(x^2 + h_odd^2)` (strictly odd H1, H3, H5...)
        // 3) Frame-slot aperture pinch `x^2 / (x^2 + h_even^2)` (strictly even H2, H4, H6..., zero at rest)
        // Orthogonality guarantees ZERO spectral cancellation notches and exact odd/even control.
        let h_odd = (slit_clear * (1.22 - 0.44 * stiffness) / (0.65 + 0.45 * p_eff))
            .clamp(0.025, 0.45);
        let h_even = (h_odd * even_slit_ratio).clamp(0.025, 0.45);

        let x2 = self.x * self.x;
        let f_lin = self.x;
        let f_odd = self.x / (x2 + h_odd * h_odd).sqrt();
        let f_even = x2 / (x2 + h_even * h_even);

        let sqrt_dp = p_eff.max(0.0).sqrt();
        let flow_ac = sqrt_dp * (f_lin * lin_mix + f_odd * odd_sat_mix + f_even * even_asym_mix);

        // Acoustic radiation combines dipole differentiated slit flow (bright reed buzz)
        // and monopole chamber pressure flow (warm fundamental body)
        let d_flow = (flow_ac - self.prev_flow) * (0.48 / self.w_t.max(0.008)).clamp(0.5, 16.0);
        self.prev_flow = flow_ac;

        let out = flow_ac * (1.0 - deriv_mix) + d_flow * deriv_mix * 0.44;
        out * 0.62
    }
}

/// One polyphonic free-reed voice (up to 4 reed ranks: L, M1, M2, H).
struct Voice {
    active: bool,
    held: bool,
    sustained: bool,
    note: u8,
    velocity: f64,
    age: u64,
    /// Bellows valve envelope (0..1).
    env: f64,
    /// Per-note stereo pan gains (left, right).
    pan_l: f64,
    pan_r: f64,
    /// Four reed ranks: [L (16'), M1 (8' dry), M2 (8' wet/musette), H (4')].
    ranks: [ReedOsc; MAX_RANKS],
    /// Short pallet/button key-click burst envelope.
    click_env: f64,
    click_sign: f64,
}

impl Voice {
    fn new() -> Self {
        Self {
            active: false,
            held: false,
            sustained: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            env: 0.0,
            pan_l: 0.7071,
            pan_r: 0.7071,
            ranks: [ReedOsc::new(); MAX_RANKS],
            click_env: 0.0,
            click_sign: 1.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.sustained = false;
        self.env = 0.0;
        self.click_env = 0.0;
        for r in &mut self.ranks {
            r.reset();
        }
    }
}

/// Clean-room polyphonic Free-Reed physical modeling synthesizer.
pub struct FreeReedSynth {
    kind: FreeReedKind,
    spec: FreeReedSpec,
    fs: f64,
    rng: Rng,
    pink: PinkNoise,
    voices: [Voice; MAX_VOICES],
    voice_age: u64,
    sample_counter: u32,

    // Normalized 0..1 controls (exact round-trip)
    ctrl: [f64; NUM_CONTROLS],

    // MIDI & MPE performance state
    bend_range: f64,
    bend_semitones: f64,
    chan_pressure: f64,
    poly_pressure: [f64; 128],
    note_bend: [f64; 128],
    note_timbre: [f64; 128],
    sustain_pedal: bool,

    // Tuning
    a4_hz: f64,
    micro_cents: [f64; 12],

    // 5-domain physical wear
    wear: Wear,

    // LFO phases (vibrato, bellows shake, organic breath/bellows sway)
    vib_phase: f64,
    shake_phase: f64,
    sway_phase: f64,

    // Smoothed global parameters (updated per-sample for buffer-size invariance)
    expr_smooth: f64,
    vol_smooth: f64,

    // Resonant reed-box / cabinet / hand-cup formant filters (stereo)
    formant_l: [Biquad; 4],
    formant_r: [Biquad; 4],
    shelf_l: Biquad,
    shelf_r: Biquad,
    wah_l: Biquad,
    wah_r: Biquad,
    tone_lp_l: Biquad,
    tone_lp_r: Biquad,
    body_hp_l: Biquad,
    body_hp_r: Biquad,

    // Bellows air hiss & mechanical key-click filters
    air_bp: Biquad,
    air_lp: OnePole,
    click_bp: Biquad,

    // Stage ambience & output DC blockers
    ambience: StageAmbience,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
}

impl FreeReedSynth {
    pub fn new(kind: FreeReedKind, fs: f64, seed: u64) -> Self {
        let fs = fs.max(8_000.0);
        let spec = kind.spec();

        let mut ctrl = [0.0; NUM_CONTROLS];
        ctrl[Ctrl::Expression as usize] = 0.78;
        ctrl[Ctrl::VibratoDepth as usize] = 0.08;
        ctrl[Ctrl::VibratoRate as usize] = 0.42;
        ctrl[Ctrl::Musette as usize] = spec.default_musette;
        ctrl[Ctrl::BellowsShake as usize] = 0.0;
        ctrl[Ctrl::Register as usize] = spec.default_register;
        ctrl[Ctrl::Brightness as usize] = spec.default_brightness;
        ctrl[Ctrl::HandWah as usize] = spec.default_hand_wah;
        ctrl[Ctrl::AirNoise as usize] = spec.default_air_noise;
        ctrl[Ctrl::KeyClick as usize] = spec.default_key_click;
        ctrl[Ctrl::ReedStiffness as usize] = spec.default_stiffness;
        ctrl[Ctrl::Attack as usize] = spec.default_attack;
        ctrl[Ctrl::Room as usize] = spec.default_room;
        ctrl[Ctrl::Volume as usize] = 0.80;

        let mut ambience = StageAmbience::new(fs);
        ambience.amount = spec.default_room;
        ambience.room_size = match kind {
            FreeReedKind::ReedOrgan => 1.05,
            FreeReedKind::Accordion => 0.82,
            FreeReedKind::Bandoneon => 0.72,
            FreeReedKind::Harmonica => 0.65,
        };
        ambience.damping = match kind {
            FreeReedKind::ReedOrgan => 0.62,
            _ => 0.48,
        };
        ambience.update();

        let mut air_lp = OnePole::new();
        air_lp.set_cutoff(fs, spec.air_bp_hz * 1.4);

        let mut synth = Self {
            kind,
            spec,
            fs,
            rng: Rng::new(seed ^ 0x4652_4545_5245_4544),
            pink: PinkNoise::new(seed.wrapping_add(0x1357_9BDF)),
            voices: std::array::from_fn(|_| Voice::new()),
            voice_age: 0,
            sample_counter: 0,
            ctrl,
            bend_range: 2.0,
            bend_semitones: 0.0,
            chan_pressure: 0.0,
            poly_pressure: [0.0; 128],
            note_bend: [0.0; 128],
            note_timbre: [0.5; 128],
            sustain_pedal: false,
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            wear: Wear::default(),
            vib_phase: 0.0,
            shake_phase: 0.0,
            sway_phase: 0.0,
            expr_smooth: ctrl[Ctrl::Expression as usize],
            vol_smooth: ctrl[Ctrl::Volume as usize],
            formant_l: [Biquad::bypass(); 4],
            formant_r: [Biquad::bypass(); 4],
            shelf_l: Biquad::high_shelf(fs, spec.hi_shelf_hz, 0.85, spec.hi_shelf_db),
            shelf_r: Biquad::high_shelf(fs, spec.hi_shelf_hz, 0.85, spec.hi_shelf_db),
            wah_l: Biquad::bypass(),
            wah_r: Biquad::bypass(),
            tone_lp_l: Biquad::lowpass(fs, spec.lp_base_hz, 0.707),
            tone_lp_r: Biquad::lowpass(fs, spec.lp_base_hz, 0.707),
            body_hp_l: Biquad::highpass(fs, spec.hp_hz, 0.707),
            body_hp_r: Biquad::highpass(fs, spec.hp_hz, 0.707),
            air_bp: Biquad::bandpass_peak(fs, spec.air_bp_hz, 0.9),
            air_lp,
            click_bp: Biquad::bandpass_peak(fs, spec.click_hz, 1.8),
            ambience,
            dc_l: DcBlocker::new(fs, 16.0),
            dc_r: DcBlocker::new(fs, 16.0),
        };
        synth.update_body_filters(true);
        synth
    }

    pub fn kind(&self) -> FreeReedKind {
        self.kind
    }

    /// Compute rank gain weights `[L, M1, M2, H]` smoothly from `register` in `[0, 1]`.
    /// - `0.00`: L (16' Bassoon)
    /// - `0.33`: M (8' Clarinet / single reed)
    /// - `0.66`: MM (8' + 8' Musette)
    /// - `1.00`: LMMH (Full 4-rank Master)
    #[inline]
    fn rank_gains(&self) -> [f64; MAX_RANKS] {
        let r = self.ctrl[Ctrl::Register as usize].clamp(0.0, 1.0);
        let mus = self.ctrl[Ctrl::Musette as usize].clamp(0.0, 1.0);
        match self.kind {
            FreeReedKind::Harmonica => {
                // Single reed by default; pushing register/musette blends octave/tremolo reed
                let m1 = 1.0;
                let m2 = ((r - 0.45) / 0.55).clamp(0.0, 1.0) * (0.45 + 0.55 * mus);
                let l = ((0.25 - r) / 0.25).clamp(0.0, 1.0) * 0.55;
                let h = ((r - 0.75) / 0.25).clamp(0.0, 1.0) * 0.35;
                normalize_ranks([l, m1, m2, h])
            }
            FreeReedKind::Bandoneon => {
                // Dry double-reed core with optional 16' low octave & 4' bite
                let l = if r < 0.33 {
                    1.0 - (r / 0.33) * 0.65
                } else {
                    ((r - 0.66) / 0.34).clamp(0.0, 1.0) * 0.75
                };
                let m1 = (0.35 + (r / 0.33).min(1.0) * 0.65).min(1.0);
                let m2 = ((r - 0.28) / 0.38).clamp(0.0, 1.0) * 0.85;
                let h = ((r - 0.68) / 0.32).clamp(0.0, 1.0) * 0.55;
                normalize_ranks([l, m1, m2, h])
            }
            FreeReedKind::ReedOrgan => {
                // Harmonium stops:
                //   0.00 = warm 16' Bassoon
                //   0.33 = 8' Principal
                //   0.55 = 8' + 4' Octave Coupler (classic pump harmonium)
                //   1.00 = 16' + 8' + 8' celeste + 4' Full Tutti
                let l = if r < 0.28 {
                    1.0 - (r / 0.28)
                } else if r > 0.78 {
                    ((r - 0.78) / 0.22).clamp(0.0, 1.0) * 0.70
                } else {
                    0.0
                };
                let m1 = (0.35 + (r / 0.28).min(1.0) * 0.65).min(1.0);
                let m2 = ((r - 0.40) / 0.40).clamp(0.0, 1.0) * 0.45;
                let h = ((r - 0.30) / 0.28).clamp(0.0, 1.0) * 0.95;
                normalize_ranks([l, m1, m2, h])
            }
            FreeReedKind::Accordion => {
                // Classic 4-register progression: L -> M -> MM -> LMMH
                let l = if r <= 0.333 {
                    1.0 - (r / 0.333)
                } else if r >= 0.667 {
                    (r - 0.667) / 0.333
                } else {
                    0.0
                };
                let m1 = if r <= 0.333 {
                    r / 0.333
                } else {
                    1.0
                };
                let m2 = ((r - 0.333) / 0.334).clamp(0.0, 1.0);
                let h = ((r - 0.667) / 0.333).clamp(0.0, 1.0) * 0.72;
                normalize_ranks([l, m1, m2, h])
            }
        }
    }

    /// Update cabinet/body formants, hand-wah filter, and tone lowpass smoothly.
    fn update_body_filters(&mut self, reset_state: bool) {
        let struct_wear = if self.wear.is_mint() {
            0.0
        } else {
            self.wear.level(WearDomain::Structure)
        };

        for idx in 0..4 {
            let (mut f0, mut q, mut g_db) = self.spec.formants[idx];
            if struct_wear > 0.0 {
                // Deterministic warped wooden box / aged reed-block resonance
                let df = self.wear.part_gauss(100 + idx as u32, 0x5701) * 0.075 * struct_wear;
                let dq = self.wear.part_gauss(100 + idx as u32, 0x5702) * 0.22 * struct_wear;
                let dg = self.wear.part_gauss(100 + idx as u32, 0x5703) * 2.2 * struct_wear;
                f0 = (f0 * (1.0 + df)).clamp(80.0, self.fs * 0.42);
                q = (q * (1.0 + dq)).clamp(0.45, 6.0);
                g_db = (g_db + dg).clamp(-12.0, 12.0);
            }
            let fl = Biquad::peaking(self.fs, f0, q, g_db);
            // Subtle stereo cabinet asymmetry for natural acoustic width
            let fr = Biquad::peaking(self.fs, (f0 * 1.024).min(self.fs * 0.44), q, g_db);
            if reset_state {
                self.formant_l[idx] = fl;
                self.formant_r[idx] = fr;
            } else {
                self.formant_l[idx].set_coeffs_from(fl);
                self.formant_r[idx].set_coeffs_from(fr);
            }
        }

        let sh_l = Biquad::high_shelf(self.fs, self.spec.hi_shelf_hz, 0.85, self.spec.hi_shelf_db);
        let sh_r = Biquad::high_shelf(self.fs, self.spec.hi_shelf_hz, 0.85, self.spec.hi_shelf_db);
        if reset_state {
            self.shelf_l = sh_l;
            self.shelf_r = sh_r;
        } else {
            self.shelf_l.set_coeffs_from(sh_l);
            self.shelf_r.set_coeffs_from(sh_r);
        }

        // Cup-hand wah / grille-shutter formant filter
        let wah = self.ctrl[Ctrl::HandWah as usize].clamp(0.0, 1.0);
        let (w_lo, w_hi) = self.spec.wah_range_hz;
        let wah_fc = w_lo * (w_hi / w_lo).powf(wah);
        // Stronger resonant peak in mid-cupped region, smoother when fully open
        let wah_gain = self.spec.wah_gain_db * (0.45 + 0.55 * (1.0 - (wah - 0.45).abs() * 1.4).max(0.0));
        let wl = Biquad::peaking(self.fs, wah_fc, self.spec.wah_q, wah_gain);
        let wr = Biquad::peaking(self.fs, (wah_fc * 1.015).min(self.fs * 0.44), self.spec.wah_q, wah_gain);
        if reset_state {
            self.wah_l = wl;
            self.wah_r = wr;
        } else {
            self.wah_l.set_coeffs_from(wl);
            self.wah_r.set_coeffs_from(wr);
        }

        // Brightness + expression-coupled tone lowpass (cupped hand also darkens highs)
        let bright = self.ctrl[Ctrl::Brightness as usize].clamp(0.0, 1.0);
        let hand_darken = if self.kind == FreeReedKind::Harmonica {
            0.42 + 0.58 * wah.min(0.65) / 0.65
        } else {
            0.80 + 0.20 * wah
        };
        let loss_wear = if self.wear.is_mint() {
            0.0
        } else {
            self.wear.level(WearDomain::Loss)
        };
        let lp_fc = (self.spec.lp_base_hz
            * (0.28 + 1.55 * bright * bright)
            * hand_darken
            * (1.0 - 0.24 * loss_wear))
            .clamp(380.0, self.fs * 0.44);
        let lpl = Biquad::lowpass(self.fs, lp_fc, 0.72);
        let lpr = Biquad::lowpass(self.fs, lp_fc, 0.72);
        if reset_state {
            self.tone_lp_l = lpl;
            self.tone_lp_r = lpr;
        } else {
            self.tone_lp_l.set_coeffs_from(lpl);
            self.tone_lp_r.set_coeffs_from(lpr);
        }
    }

    /// Compute the fundamental frequency in Hz for a MIDI note (with A4, micro-tuning,
    /// global pitch bend, MPE note bend, vibrato, and pressure pitch pull).
    #[inline]
    fn note_base_hz(&self, note: u8, vib_cents: f64, pressure: f64) -> f64 {
        let pc = (note % 12) as usize;
        let mpe_st = self.note_bend[note as usize & 127];
        // Slight flatward pitch pull under heavy bellows/draw pressure (real free-reed physics!)
        let stiff = self.ctrl[Ctrl::ReedStiffness as usize];
        let pull_cents = -self.spec.pressure_pitch_pull_cents * pressure * (1.25 - 0.65 * stiff);
        let total_st = (note as f64 - 69.0)
            + self.bend_semitones
            + mpe_st
            + (self.micro_cents[pc] + vib_cents + pull_cents) / 100.0;
        self.a4_hz * (total_st / 12.0).exp2()
    }

    /// Update all active voices' reed frequencies and Qs (called every `CTRL_INTERVAL` samples).
    fn update_voice_tuning(&mut self, vib_cents: f64, global_pressure: f64) {
        let musette_cents = self.ctrl[Ctrl::Musette as usize] * self.spec.musette_max_cents;
        let mint = self.wear.is_mint();
        let w_tune = if mint { 0.0 } else { self.wear.level(WearDomain::Tuning) };
        let w_loss = if mint { 0.0 } else { self.wear.level(WearDomain::Loss) };

        // Rank octave multipliers: L (16'), M1 (8' dry), M2 (8' musette), H (4' with organic ~2c chorus)
        let h_detune = if self.kind == FreeReedKind::ReedOrgan {
            2.0 * (2.2_f64 / 1200.0).exp2()
        } else {
            2.0 * (1.2_f64 / 1200.0).exp2()
        };
        let rank_mults = [0.5, 1.0, (musette_cents / 1200.0).exp2(), h_detune];

        for v_idx in 0..MAX_VOICES {
            if !self.voices[v_idx].active {
                continue;
            }
            let note = self.voices[v_idx].note;
            let p_note = (global_pressure + 0.35 * self.poly_pressure[note as usize & 127]).clamp(0.0, 1.4);
            let f0 = self.note_base_hz(note, vib_cents, p_note);

            for r_idx in 0..MAX_RANKS {
                let mut f_rank = f0 * rank_mults[r_idx];
                let mut q_rank = self.spec.reed_q;
                if !mint {
                    let part_id = (note as u32) * 8 + r_idx as u32;
                    if w_tune > 0.0 {
                        let drift_cents = self.wear.part_gauss(part_id, 0x1101) * 14.0 * w_tune;
                        let fault_cents = self.wear.fault(part_id, 0x1102, WearDomain::Tuning, 0.14)
                            * 28.0
                            * self.wear.part(part_id, 0x1103).signum();
                        f_rank *= ((drift_cents + fault_cents) / 1200.0).exp2();
                    }
                    if w_loss > 0.0 {
                        let q_scale = 1.0 - 0.42 * w_loss * (0.5 + 0.5 * self.wear.part(part_id, 0x2201));
                        q_rank = (q_rank * q_scale).max(8.0);
                    }
                }
                self.voices[v_idx].ranks[r_idx].set_freq(self.fs, f_rank, q_rank);
            }
        }
    }

    fn pick_voice(&self, note: u8) -> usize {
        let mut free = None;
        let mut best = 0usize;
        let mut best_score = f64::INFINITY;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
            if !v.active && free.is_none() {
                free = Some(i);
            }
            let score = if !v.held && !v.sustained {
                v.env
            } else {
                10.0 + (v.age as f64) / (self.voice_age.max(1) as f64)
            };
            if score < best_score {
                best_score = score;
                best = i;
            }
        }
        free.unwrap_or(best)
    }

    fn set_ctrl_idx(&mut self, idx: usize, norm: f64) {
        let v = norm.clamp(0.0, 1.0);
        self.ctrl[idx] = v;
        if idx == Ctrl::Room as usize {
            self.ambience.amount = v;
        } else if idx == Ctrl::Brightness as usize || idx == Ctrl::HandWah as usize {
            self.update_body_filters(false);
        }
    }
}

#[inline]
fn normalize_ranks(g: [f64; MAX_RANKS]) -> [f64; MAX_RANKS] {
    let sum_sq: f64 = g.iter().map(|x| x * x).sum();
    if sum_sq <= 1e-12 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let inv = 1.0 / sum_sq.sqrt();
    [g[0] * inv, g[1] * inv, g[2] * inv, g[3] * inv]
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.86 {
        x
    } else {
        x.signum() * (0.86 + 0.13 * ((ax - 0.86) / 0.13).tanh())
    }
}

impl PmsInstrument for FreeReedSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let idx = self.pick_voice(note);
        self.voice_age = self.voice_age.wrapping_add(1);
        let age = self.voice_age;
        let vel = (velocity as f64 / 127.0).clamp(0.05, 1.0);

        // Stereo reed-block spread: bass slightly left, treble slightly right
        let pan = (((note as f64 - 60.0) / 36.0).clamp(-1.0, 1.0)) * self.spec.stereo_width;
        let pan_ang = (pan + 1.0) * 0.25 * std::f64::consts::PI;
        let pan_l = pan_ang.cos();
        let pan_r = pan_ang.sin();

        let retrigger = self.voices[idx].active && self.voices[idx].note == note;
        let v = &mut self.voices[idx];
        v.active = true;
        v.held = true;
        v.sustained = false;
        v.note = note;
        v.velocity = vel;
        v.age = age;
        v.pan_l = pan_l;
        v.pan_r = pan_r;
        v.click_env = 0.55 + 0.45 * vel;
        v.click_sign = 1.0;

        if !retrigger {
            v.env = self.spec.init_valve * (0.65 + 0.35 * vel);
            for r in &mut v.ranks {
                r.reset();
                r.speak_env = self.spec.init_kick * vel;
            }
        }

        // Update frequencies immediately so the first sample has exact pitch
        let vib_cents = 0.0;
        let global_p = self.expr_smooth;
        self.update_voice_tuning(vib_cents, global_p);

        // Deterministic aerodynamic kick to initiate reed self-oscillation smoothly
        for r_idx in 0..MAX_RANKS {
            let sign = if (note as usize + r_idx) % 2 == 0 { 1.0 } else { -1.0 };
            self.voices[idx].ranks[r_idx].kick(self.spec.init_kick * vel * sign);
        }
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note && v.held {
                v.held = false;
                if self.sustain_pedal {
                    v.sustained = true;
                } else {
                    // Subtle pallet release click
                    v.click_env = v.click_env.max(0.22);
                    v.click_sign = -0.6;
                }
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = value as f64 / 127.0;
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_pedal && !down {
                    for v in &mut self.voices {
                        if v.sustained {
                            v.sustained = false;
                        }
                    }
                }
                self.sustain_pedal = down;
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) {
                    self.set_ctrl_idx(i, norm);
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        self.bend_semitones = ((value_14bit as f64 - 8192.0) / 8192.0).clamp(-1.0, 1.0) * self.bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones.clamp(0.0, 48.0);
    }

    fn channel_pressure(&mut self, v: f64) {
        self.chan_pressure = v.clamp(0.0, 1.0);
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        self.poly_pressure[note as usize & 127] = v.clamp(0.0, 1.0);
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        self.note_bend[note as usize & 127] = semitones.clamp(-48.0, 48.0);
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        self.note_timbre[note as usize & 127] = v.clamp(0.0, 1.0);
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        if let Some(i) = CONTROLS.iter().position(|c| c.id == id) {
            self.set_ctrl_idx(i, norm);
            true
        } else {
            false
        }
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        let i = CONTROLS.iter().position(|c| c.id == id)?;
        Some(self.ctrl[i])
    }

    fn set_wear(&mut self, wear: Wear) {
        let changed = self.wear != wear;
        self.wear = wear;
        if changed {
            self.update_body_filters(false);
        }
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(220.0, 880.0);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
    }

    fn panic(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.sustain_pedal = false;
        self.chan_pressure = 0.0;
        self.poly_pressure.fill(0.0);
        for f in &mut self.formant_l {
            f.reset();
        }
        for f in &mut self.formant_r {
            f.reset();
        }
        self.shelf_l.reset();
        self.shelf_r.reset();
        self.wah_l.reset();
        self.wah_r.reset();
        self.tone_lp_l.reset();
        self.tone_lp_r.reset();
        self.body_hp_l.reset();
        self.body_hp_r.reset();
        self.air_bp.reset();
        self.air_lp.reset();
        self.click_bp.reset();
        self.dc_l.reset();
        self.dc_r.reset();
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if n == 0 {
            return;
        }

        let mint = self.wear.is_mint();
        let w_exciter = if mint { 0.0 } else { self.wear.level(WearDomain::Exciter) };
        let w_loss = if mint { 0.0 } else { self.wear.level(WearDomain::Loss) };
        let w_noise = if mint { 0.0 } else { self.wear.level(WearDomain::Noise) };

        let vib_depth = self.ctrl[Ctrl::VibratoDepth as usize];
        let vib_hz = 2.5 + 6.5 * self.ctrl[Ctrl::VibratoRate as usize];
        let vib_inc = TWO_PI * vib_hz / self.fs;

        let shake_depth = self.ctrl[Ctrl::BellowsShake as usize];
        let shake_hz = 7.2 + 3.8 * shake_depth;
        let shake_inc = TWO_PI * shake_hz / self.fs;
        let sway_inc = TWO_PI * self.spec.sway_hz / self.fs;

        let rank_gains = self.rank_gains();
        let base_stiffness = self.ctrl[Ctrl::ReedStiffness as usize];
        let air_amt = self.ctrl[Ctrl::AirNoise as usize];
        let click_amt = self.ctrl[Ctrl::KeyClick as usize];

        let (att_min, att_max) = self.spec.attack_ms_range;
        let att_ms = att_min + (att_max - att_min) * self.ctrl[Ctrl::Attack as usize];
        let att_coeff = 1.0 - (-1.0 / (att_ms * 0.001 * self.fs).max(1.0)).exp();
        let rel_coeff = 1.0 - (-1.0 / (self.spec.release_ms * 0.001 * self.fs).max(1.0)).exp();
        let click_decay = (-1.0 / (0.011 * self.fs)).exp();

        let expr_target = self.ctrl[Ctrl::Expression as usize];
        let vol_target = self.ctrl[Ctrl::Volume as usize];
        let smooth_c = 1.0 - (-1.0 / (0.012 * self.fs)).exp();

        for i in 0..n {
            // Per-sample smoothers & LFOs (strictly buffer-size independent)
            self.expr_smooth += smooth_c * (expr_target - self.expr_smooth);
            self.vol_smooth += smooth_c * (vol_target - self.vol_smooth);

            self.vib_phase += vib_inc;
            if self.vib_phase >= TWO_PI {
                self.vib_phase -= TWO_PI;
            }
            let vib_sin = self.vib_phase.sin();
            let vib_cents = vib_sin * vib_depth * 32.0;

            self.shake_phase += shake_inc;
            if self.shake_phase >= TWO_PI {
                self.shake_phase -= TWO_PI;
            }
            let shake_mod = 1.0 - shake_depth * 0.42 * (0.5 * (1.0 - self.shake_phase.cos()));

            self.sway_phase += sway_inc;
            if self.sway_phase >= TWO_PI {
                self.sway_phase -= TWO_PI;
            }
            let sway_mod = 1.0 + self.sway_phase.sin() * self.spec.sway_depth;

            // Global bellows pressure combines expression CC 11, aftertouch, vibrato, bellows shake, and organic sway
            let vib_amp_mod = 1.0 + vib_sin * vib_depth * 0.14;
            let global_pressure = ((self.expr_smooth + 0.32 * self.chan_pressure)
                * vib_amp_mod
                * shake_mod
                * sway_mod)
                .clamp(0.0, 1.45);

            // Periodic control-rate reed tuning update (fixed 32-sample cadence)
            if self.sample_counter % CTRL_INTERVAL == 0 {
                self.update_voice_tuning(vib_cents, global_pressure);
            }
            self.sample_counter = self.sample_counter.wrapping_add(1);

            let pink = self.pink.next();
            let white = self.rng.next_bipolar();
            let air_sig = self.air_lp.process(self.air_bp.process(pink * 0.75 + white * 0.25));

            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            let mut total_valve_open = 0.0;
            let mut click_sum = 0.0;

            for v_idx in 0..MAX_VOICES {
                if !self.voices[v_idx].active {
                    continue;
                }
                let v = &mut self.voices[v_idx];
                let gate = v.held || v.sustained;
                let target_env = if gate { 1.0 } else { 0.0 };
                let coeff = if gate { att_coeff } else { rel_coeff };
                v.env += coeff * (target_env - v.env);

                // Deactivate voice once valve is closed and all reeds have rung down
                if !gate && v.env < 1e-4 && v.click_env < 1e-4 {
                    let max_e: f64 = v
                        .ranks
                        .iter()
                        .map(|r| r.x * r.x + (r.v / r.w_t) * (r.v / r.w_t))
                        .fold(0.0, f64::max);
                    if max_e < 1e-7 {
                        v.active = false;
                        continue;
                    }
                }

                let note = v.note;
                let note_i = note as usize & 127;
                let p_poly = self.poly_pressure[note_i];
                let mpe_timbre = self.note_timbre[note_i];

                // Effective bellows pressure across this voice's reed chamber
                let vel_scale = 0.42 + 0.58 * v.velocity;
                let shaped_env = if self.spec.env_shape_exp > 1.01 {
                    v.env.max(0.0).powf(self.spec.env_shape_exp)
                } else {
                    v.env
                };
                let mut voice_p = shaped_env * vel_scale * (global_pressure + 0.35 * p_poly);

                // Per-note exciter & loss wear (zero cost / bit-identical when mint)
                let mut voice_stiff = (base_stiffness + (mpe_timbre - 0.5) * 0.35).clamp(0.0, 1.0);
                if !mint {
                    if w_exciter > 0.0 {
                        let ds = self.wear.part_gauss(note as u32, 0x3301) * 0.28 * w_exciter;
                        voice_stiff = (voice_stiff + ds).clamp(0.0, 1.0);
                        let sluggish = self.wear.fault(note as u32, 0x3302, WearDomain::Exciter, 0.12);
                        voice_p *= 1.0 - 0.32 * sluggish;
                    }
                    if w_loss > 0.0 {
                        // Leaky pallet reduces effective reed pressure slightly
                        let leak = 0.5 * (self.wear.part(note as u32, 0x4401) + 1.0) * w_loss;
                        voice_p *= 1.0 - 0.18 * leak;
                    }
                }

                let mut voice_out = 0.0;
                for r_idx in 0..MAX_RANKS {
                    let g = rank_gains[r_idx];
                    if g <= 1e-5 {
                        continue;
                    }
                    let reed_s = v.ranks[r_idx].tick(
                        voice_p,
                        self.spec.slit_clear,
                        self.spec.even_slit_ratio,
                        voice_stiff,
                        self.spec.lin_mix,
                        self.spec.odd_sat_mix,
                        self.spec.even_asym_mix,
                        self.spec.flow_deriv_mix,
                        white,
                    );
                    voice_out += reed_s * g;
                }

                // Mechanical pallet / button key-click burst
                if v.click_env > 1e-5 {
                    let click_boost = if mint { 1.0 } else { 1.0 + 1.45 * w_noise };
                    click_sum += v.click_env * v.click_sign * click_boost;
                    v.click_env *= click_decay;
                }

                total_valve_open += v.env * vel_scale;
                sum_l += voice_out * v.pan_l;
                sum_r += voice_out * v.pan_r;
            }

            // Bellows air-hiss turbulence (proportional to active air flow + leaky bellows wear)
            let leak_air = if mint { 0.0 } else { w_loss * 0.18 * global_pressure };
            let active_air = (total_valve_open.min(2.5) * 0.38 * global_pressure * air_amt) + leak_air;
            let air_out = air_sig * active_air * 0.22;

            // Mechanical key-click burst shaped by wooden pallet resonator
            let click_out = self.click_bp.process(white * click_sum) * click_amt * 0.24;

            // Subtle aged-reed chatter/rattle noise when WearDomain::Noise > 0
            let wear_rattle = if mint || w_noise <= 0.0 {
                0.0
            } else {
                white * total_valve_open.min(1.5) * w_noise * 0.012
            };

            let mut l = sum_l + air_out + click_out * 0.85 + wear_rattle;
            let mut r = sum_r + air_out * 0.92 + click_out * 1.15 - wear_rattle;

            // 4-band resonant reed-box / wooden cabinet formants + upper-air high shelf
            for k in 0..4 {
                l = self.formant_l[k].process(l);
                r = self.formant_r[k].process(r);
            }
            l = self.shelf_l.process(l);
            r = self.shelf_r.process(r);

            // Cup-hand wah / grille-shutter formant + tone lowpass + body highpass
            l = self.body_hp_l.process(self.tone_lp_l.process(self.wah_l.process(l)));
            r = self.body_hp_r.process(self.tone_lp_r.process(self.wah_r.process(r)));

            let gain = self.spec.output_gain * self.vol_smooth * 0.85;
            let (al, ar) = self.ambience.process_stereo(l * gain, r * gain);
            out_l[i] = soft_limit(self.dc_l.process(al) as f32);
            out_r[i] = soft_limit(self.dc_r.process(ar) as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;
    const ALL_KINDS: [FreeReedKind; 4] = [
        FreeReedKind::Accordion,
        FreeReedKind::Bandoneon,
        FreeReedKind::Harmonica,
        FreeReedKind::ReedOrgan,
    ];

    #[test]
    fn all_models_are_audible_finite_and_bounded() {
        for kind in ALL_KINDS {
            let mut synth = FreeReedSynth::new(kind, FS, 42);
            // Play a C major triad to exercise polyphony + musette chorus
            synth.note_on(60, 100);
            synth.note_on(64, 92);
            synth.note_on(67, 96);

            let (mut l, mut r) = (vec![0.0_f32; 24_000], vec![0.0_f32; 24_000]);
            synth.render(&mut l, &mut r);

            assert!(
                l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0),
                "{:?}: non-finite or out-of-bounds sample",
                kind
            );
            let rms = (l.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / l.len() as f64).sqrt();
            assert!(rms > 0.015, "{:?}: too quiet (rms={rms})", kind);

            synth.note_off(60);
            synth.note_off(64);
            synth.note_off(67);
            synth.panic();
        }
    }

    #[test]
    fn controls_are_valid_unique_and_round_trip_exact() {
        let synth = FreeReedSynth::new(FreeReedKind::Accordion, FS, 1);
        let table = synth.controls();
        assert_eq!(table.len(), 14);

        for (i, c) in table.iter().enumerate() {
            assert!(
                table[..i].iter().all(|o| o.id != c.id),
                "duplicate control id {}",
                c.id
            );
            if let Some(cc) = c.cc {
                assert!(
                    !(102..=112).contains(&cc)
                        && ![6, 38, 98, 99, 100, 101].contains(&cc)
                        && cc < 120,
                    "{} uses reserved CC {cc}",
                    c.id
                );
                assert!(
                    table[..i].iter().all(|o| o.cc != Some(cc)),
                    "duplicate CC {cc}"
                );
            }
        }

        let mut synth = FreeReedSynth::new(FreeReedKind::Accordion, FS, 1);
        for c in table {
            let orig = synth.get_control(c.id).expect("readable control");
            assert!((0.0..=1.0).contains(&orig));
            for &val in &[0.0, 0.25, 0.5, 0.73, 1.0] {
                assert!(synth.set_control(c.id, val));
                let got = synth.get_control(c.id).unwrap();
                assert!((got - val).abs() < 1e-12, "{}: set {val} got {got}", c.id);
            }
        }
        assert!(!synth.set_control("nonexistent_ctrl", 0.5));
        assert!(synth.get_control("nonexistent_ctrl").is_none());
    }

    #[test]
    fn zero_wear_is_bit_identical_and_nonzero_wear_changes_sound() {
        for kind in ALL_KINDS {
            let render = |wear: Option<Wear>| {
                let mut s = FreeReedSynth::new(kind, FS, 7);
                if let Some(w) = wear {
                    s.set_wear(w);
                }
                s.note_on(62, 100);
                let (mut l, mut r) = (vec![0.0_f32; 12_000], vec![0.0_f32; 12_000]);
                s.render(&mut l, &mut r);
                (l, r)
            };

            let (mint_l, mint_r) = render(None);
            let (zero_l, zero_r) = render(Some(Wear::new(0.0, 99)));
            assert_eq!(mint_l, zero_l, "{:?}: wear=0.0 altered left channel", kind);
            assert_eq!(mint_r, zero_r, "{:?}: wear=0.0 altered right channel", kind);

            let (worn_l, worn_r) = render(Some(Wear::new(0.75, 99)));
            let diff: f64 = mint_l
                .iter()
                .zip(&worn_l)
                .chain(mint_r.iter().zip(&worn_r))
                .map(|(&a, &b)| ((a - b) as f64).abs())
                .sum::<f64>()
                / (2 * mint_l.len()) as f64;
            assert!(diff > 1e-3, "{:?}: nonzero wear had negligible effect ({diff})", kind);
        }
    }

    #[test]
    fn buffer_size_invariance_holds() {
        let run = |block: usize| {
            let mut s = FreeReedSynth::new(FreeReedKind::Accordion, FS, 5);
            s.note_on(64, 96);
            let mut out = Vec::with_capacity(9_600);
            for _ in 0..(9_600 / block) {
                let (mut l, mut r) = (vec![0.0_f32; block], vec![0.0_f32; block]);
                s.render(&mut l, &mut r);
                out.extend_from_slice(&l);
            }
            out
        };
        let a = run(32);
        let b = run(4_800);
        assert_eq!(a, b, "render output should be bit-identical across buffer sizes");
    }

    #[test]
    fn pitch_accuracy_and_bend_work() {
        let mut s = FreeReedSynth::new(FreeReedKind::Harmonica, FS, 3);
        s.set_control("musette", 0.0);
        s.set_control("vibrato_depth", 0.0);
        s.set_control("room", 0.0);
        s.set_control("air_noise", 0.0);
        s.set_control("reed_stiffness", 0.9);
        s.set_bend_range(12.0);
        s.pitch_bend(8192 + 4096); // +6 semitones
        s.note_on(60, 100);

        let n = 24_000;
        let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
        s.render(&mut l, &mut r);
        s.render(&mut l, &mut r);

        // Autocorrelation pitch estimate around F#4 (~370 Hz -> lag ~130 samples)
        let best = (60..400)
            .map(|k| {
                let c: f64 = (0..n - 400).map(|i| (l[i] as f64) * (l[i + k] as f64)).sum();
                (k, c)
            })
            .collect::<Vec<_>>();
        let top = best.iter().map(|b| b.1).fold(0.0_f64, f64::max);
        let idx = (1..best.len() - 1)
            .find(|&i| best[i].1 > 0.90 * top && best[i].1 >= best[i - 1].1 && best[i].1 >= best[i + 1].1)
            .expect("clear pitch peak");
        let est_hz = FS / best[idx].0 as f64;
        let expected_hz = 440.0 * ((66.0_f64 - 69.0) / 12.0).exp2();
        let cents_err = 1200.0 * (est_hz / expected_hz).log2();
        assert!(
            cents_err.abs() < 25.0,
            "expected ~{expected_hz:.1} Hz, got {est_hz:.1} Hz ({cents_err:.1} cents)"
        );
    }
}
