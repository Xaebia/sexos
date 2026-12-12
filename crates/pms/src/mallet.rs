//! Clean-room, zero-dependency physical modeling engine for tuned mallet
//! instruments and hand percussion.
//!
//! Models seven distinct acoustic instruments using coupled-form complex-phasor
//! modal banks, velocity-shortened Hertzian contact pulses, coupled
//! Helmholtz/cavity resonators, and 5-domain deterministic physical [`Wear`]:
//!
//! - [`MalletKind::Marimba`] — Arch-cut Honduras rosewood bars (`1 : 4.0 : 8.4`)
//!   coupled to tuned aluminum Helmholtz resonator tubes, struck with yarn mallets.
//! - [`MalletKind::Vibraphone`] — Aluminum alloy bars (`1 : 4.0 : 9.7`) with
//!   long singing sustain, motorized butterfly-valve tremolo fans, and CC 64
//!   damper pedal.
//! - [`MalletKind::Celesta`] — Felt-hammer-struck steel plates over wooden box
//!   resonators (pure singing fundamental + delicate high crystalline overtones).
//! - [`MalletKind::Steelpan`] — Hammered concave steel membrane with tuned
//!   harmonic coupling (`1 : 2 : 3 : 4 : 6 : 8`), sympathetic skirt modes, and
//!   velocity-driven metallic shimmer bloom.
//! - [`MalletKind::TubularBells`] — Heavy bronze chimes with classic strike-tone
//!   inharmonic partials (`0.50, 1.0, 1.19, 1.50, 2.0, 2.51, 2.98, 3.62`) and
//!   nonlinear high-mode shimmer bloom.
//! - [`MalletKind::Bongos`] — Macho & Hembra wooden-shell circular membranes with
//!   Bessel mode ratios (`1.0, 1.593, 2.136, 2.295, 2.653, 2.917`),
//!   velocity-dependent tension-stretch pitch drop, and Open / Slap / Muted
//!   hand-strike zones.
//! - [`MalletKind::Congas`] — Quinto / Conga / Tumba deep-barrel shells with
//!   coupled air-cavity resonance, hand-palm thump transient, open tone vs crisp
//!   slap crack, and tension-stretch pitch bend.

use std::f64::consts::PI;

use crate::dsp::{Biquad, DcBlocker, OnePole, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 16;
const MAX_MODES: usize = 14;
const CTRL_BLOCK: usize = 32;

/// The seven mallet and hand percussion acoustic models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MalletKind {
    Marimba,
    Vibraphone,
    Celesta,
    Steelpan,
    TubularBells,
    Bongos,
    Congas,
}

/// Static control table for [`MalletSynth`]. Order is the NRPN index.
pub static MALLET_CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("mallet_hardness", "Mallet Hardness", ControlGroup::Excitation, Some(70)),
    ControlSpec::new("strike_pos", "Strike Position", ControlGroup::Excitation, Some(74)),
    ControlSpec::new("resonator", "Resonator", ControlGroup::Resonator, Some(21)),
    ControlSpec::new("damping", "Damping", ControlGroup::Resonator, Some(22)),
    ControlSpec::new("motor_speed", "Motor Speed", ControlGroup::Mechanics, Some(1)),
    ControlSpec::new("motor_depth", "Motor Depth", ControlGroup::Mechanics, Some(23)),
    ControlSpec::new("slap_amount", "Slap Amount", ControlGroup::Excitation, Some(24)),
    ControlSpec::new("pitch_glide", "Pitch Glide", ControlGroup::Performance, Some(25)),
    ControlSpec::new("bloom", "Bronze Bloom", ControlGroup::Resonator, Some(26)),
    ControlSpec::new("room", "Room", ControlGroup::Space, Some(91)),
    ControlSpec::new("room_size", "Room Size", ControlGroup::Space, Some(90)),
    ControlSpec::new("volume", "Volume", ControlGroup::Performance, Some(7)),
];

/// Normalized 0..1 control parameters for [`MalletSynth`].
#[derive(Clone, Copy, Debug)]
pub struct MalletParams {
    pub mallet_hardness: f64,
    pub strike_pos: f64,
    pub resonator: f64,
    pub damping: f64,
    pub motor_speed: f64,
    pub motor_depth: f64,
    pub slap_amount: f64,
    pub pitch_glide: f64,
    pub bloom: f64,
    pub room: f64,
    pub room_size: f64,
    pub volume: f64,
}

impl MalletParams {
    pub fn defaults_for(kind: MalletKind) -> Self {
        match kind {
            MalletKind::Marimba => Self {
                mallet_hardness: 0.48,
                strike_pos: 0.45,
                resonator: 0.72,
                damping: 0.25,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.0,
                pitch_glide: 0.0,
                bloom: 0.04,
                room: 0.28,
                room_size: 0.48,
                volume: 0.80,
            },
            MalletKind::Vibraphone => Self {
                mallet_hardness: 0.50,
                strike_pos: 0.44,
                resonator: 0.80,
                damping: 0.16,
                motor_speed: 0.42,
                motor_depth: 0.34,
                slap_amount: 0.0,
                pitch_glide: 0.0,
                bloom: 0.14,
                room: 0.34,
                room_size: 0.56,
                volume: 0.80,
            },
            MalletKind::Celesta => Self {
                mallet_hardness: 0.46,
                strike_pos: 0.46,
                resonator: 0.86,
                damping: 0.18,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.0,
                pitch_glide: 0.0,
                bloom: 0.06,
                room: 0.34,
                room_size: 0.56,
                volume: 0.80,
            },
            MalletKind::Steelpan => Self {
                mallet_hardness: 0.52,
                strike_pos: 0.48,
                resonator: 0.55,
                damping: 0.22,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.0,
                pitch_glide: 0.0,
                bloom: 0.28,
                room: 0.30,
                room_size: 0.50,
                volume: 0.80,
            },
            MalletKind::TubularBells => Self {
                mallet_hardness: 0.68,
                strike_pos: 0.35,
                resonator: 0.65,
                damping: 0.14,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.0,
                pitch_glide: 0.0,
                bloom: 0.62,
                room: 0.52,
                room_size: 0.72,
                volume: 0.80,
            },
            MalletKind::Bongos => Self {
                mallet_hardness: 0.60,
                strike_pos: 0.40,
                resonator: 0.62,
                damping: 0.32,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.45,
                pitch_glide: 0.55,
                bloom: 0.0,
                room: 0.24,
                room_size: 0.40,
                volume: 0.82,
            },
            MalletKind::Congas => Self {
                mallet_hardness: 0.50,
                strike_pos: 0.42,
                resonator: 0.78,
                damping: 0.28,
                motor_speed: 0.0,
                motor_depth: 0.0,
                slap_amount: 0.40,
                pitch_glide: 0.62,
                bloom: 0.0,
                room: 0.28,
                room_size: 0.45,
                volume: 0.82,
            },
        }
    }
}

/// Static modal profile for an acoustic model.
struct ModalSpec {
    count: usize,
    ratios: [f64; MAX_MODES],
    amps: [f64; MAX_MODES],
    /// Early decay rate in 1/s (0..180 ms) at reference pitch.
    sigmas_early: [f64; MAX_MODES],
    /// Late singing-tail decay rate in 1/s (> 200 ms) at reference pitch.
    sigmas_late: [f64; MAX_MODES],
    /// Two-stage decay transition time constant (seconds).
    stage_tau_s: f64,
    /// Mode stereo pan polarity (-1..+1) for authentic acoustic width.
    stereo: [f64; MAX_MODES],
}

fn modal_spec(kind: MalletKind) -> ModalSpec {
    match kind {
        MalletKind::Marimba => ModalSpec {
            // Arch-cut Honduras rosewood bars (studio-miked fullness calibrated to G4/C5/C6):
            // Rich 1.0x fundamental + strong arch-cut 4.01x woody octave-2 overtone + 8.38x/12.57x
            // yarn-mallet articulation + wood bar sidebands (0.96, 1.03, 1.09)
            // + warm rosewood frame/resonator-rail body modes (340 Hz, 680 Hz assigned in trigger).
            count: 10,
            ratios: [1.0, 4.01, 8.38, 12.57, 1.09, 0.96, 1.03, 17.1, 0.50, 0.80, 0.0, 0.0, 0.0, 0.0],
            amps: [1.00, 1.48, 1.55, 0.58, 0.042, 0.052, 0.052, 0.20, 0.012, 0.009, 0.0, 0.0, 0.0, 0.0],
            sigmas_early: [15.0, 18.5, 18.0, 19.5, 16.0, 14.5, 14.8, 22.0, 16.5, 17.5, 1.0, 1.0, 1.0, 1.0],
            sigmas_late: [11.8, 14.5, 13.5, 14.5, 11.5, 11.2, 11.5, 16.5, 12.0, 13.0, 1.0, 1.0, 1.0, 1.0],
            stage_tau_s: 0.14,
            stereo: [0.46, -0.66, 0.68, -0.66, -0.52, 0.50, -0.50, 0.60, -0.54, 0.56, 0.0, 0.0, 0.0, 0.0],
        },
        MalletKind::Vibraphone => ModalSpec {
            // Aluminum alloy bars (calibrated to Pianoteq C4/G4/C5):
            // 1.0 : 4.00 : 9.64(disp) : 13.92(disp) : 2.00 : 3.00 : 16.02
            count: 7,
            ratios: [1.0, 4.00, 9.64, 13.92, 2.002, 3.002, 16.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            amps: [1.00, 0.42, 0.72, 0.32, 0.024, 0.022, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            sigmas_early: [0.85, 4.6, 10.0, 11.0, 1.6, 2.2, 13.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            sigmas_late: [0.95, 3.8, 8.2, 9.0, 1.5, 2.0, 11.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            stage_tau_s: 0.20,
            stereo: [0.22, -0.48, 0.54, -0.58, -0.32, 0.36, -0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        MalletKind::Celesta => ModalSpec {
            // Felt-hammer-struck steel plates over wooden Helmholtz boxes (C4/C5/C6):
            // Pure singing fundamental + delicate crystalline overtones
            // + fixed wooden-cabinet body modes (220 Hz, 450 Hz assigned in trigger).
            count: 8,
            ratios: [1.0, 2.02, 2.24, 5.15, 6.12, 11.0, 0.50, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            amps: [1.00, 0.072, 0.028, 0.240, 0.075, 0.055, 0.015, 0.014, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            sigmas_early: [0.75, 4.2, 2.8, 6.2, 5.2, 9.5, 12.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            sigmas_late: [1.60, 4.5, 4.0, 5.8, 5.8, 9.0, 9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            stage_tau_s: 0.35,
            stereo: [0.16, -0.38, 0.42, -0.48, 0.50, -0.52, -0.24, 0.26, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        MalletKind::Steelpan => ModalSpec {
            // Hammered concave Trinidad steel membrane (calibrated to C4/G4/C5):
            // Fat singing harmonic stack 1 : 2 : 3 : 4 : 5 : 6 : 8 with shimmering sustain bloom
            // + warm sympathetic 55-gallon steel drum skirt & neighboring pan-bed modes (fixed Hz in trigger).
            count: 14,
            ratios: [1.0, 2.000, 2.995, 3.980, 4.980, 5.970, 8.000, 0.30, 0.40, 0.60, 0.92, 1.20, 2.40, 6.00],
            amps: [1.00, 0.80, 0.30, 0.92, 0.32, 0.18, 1.25, 0.022, 0.020, 0.032, 0.034, 0.024, 0.020, 0.024],
            sigmas_early: [6.8, 4.0, 5.6, 4.5, 5.6, 6.8, 4.4, 6.2, 6.8, 6.5, 6.5, 6.8, 7.0, 7.5],
            sigmas_late: [4.2, 3.6, 5.2, 4.2, 4.8, 6.2, 3.6, 3.6, 4.0, 3.8, 3.8, 4.0, 4.2, 4.8],
            stage_tau_s: 0.18,
            stereo: [0.48, -0.72, 0.66, -0.74, 0.68, -0.70, 0.76, -0.64, 0.66, -0.68, 0.70, -0.66, 0.68, -0.64],
        },
        MalletKind::TubularBells => ModalSpec {
            // Heavy brass/bronze orchestral chimes (Rabenstein strike-tone psychoacoustics):
            // Timoshenko bending modes n=2..11 + high shimmer modes n=12, 15
            // + 2 coupled orthogonal-polarization doublets on Strike Tone anchor modes n=4, 5 (2.00x, 2.96x)
            // so the 2 : 3 : 4 harmonic triplet locks the perceived virtual pitch to the written octave!
            count: 14,
            ratios: [0.625, 1.224, 2.005, 2.959, 4.079, 5.349, 6.753, 8.273, 9.893, 11.594, 13.41, 19.50, 2.005, 2.959],
            amps: [0.050, 0.22, 1.00, 0.94, 0.92, 0.72, 0.48, 0.30, 0.24, 0.18, 0.13, 0.095, 0.34, 0.30],
            sigmas_early: [1.30, 1.35, 0.72, 0.90, 1.02, 1.35, 2.40, 3.40, 3.90, 4.40, 3.80, 3.40, 0.82, 0.98],
            sigmas_late: [0.48, 0.68, 0.56, 0.70, 0.94, 1.42, 1.55, 2.50, 3.20, 3.80, 2.90, 2.50, 0.62, 0.76],
            stage_tau_s: 0.25,
            stereo: [-0.08, 0.09, -0.10, 0.11, -0.12, 0.12, -0.13, 0.13, -0.14, 0.14, 0.10, -0.11, 0.10, -0.11],
        },
        MalletKind::Bongos => ModalSpec {
            // Calibrated to VCSL CC0 Acoustic Bongos (Macho ~301 Hz & Hembra ~261 Hz):
            // Circular membrane Bessel modes 1.0 : 1.54 : 1.99 : 2.38 : 2.85 : 3.45
            // plus wooden-shell & rim sideband modes (1.15x, 1.65x) and subtle low shell/stand floor (m=9).
            count: 10,
            ratios: [0.95, 1.00, 1.15, 1.54, 1.65, 1.99, 2.38, 2.85, 3.45, 0.18, 0.0, 0.0, 0.0, 0.0],
            amps: [0.18, 1.00, 0.22, 0.72, 0.22, 0.24, 0.09, 0.09, 0.05, 0.0032, 0.0, 0.0, 0.0, 0.0],
            sigmas_early: [14.0, 13.5, 15.5, 13.5, 15.0, 13.5, 17.5, 19.5, 21.0, 8.0, 1.0, 1.0, 1.0, 1.0],
            sigmas_late: [10.0, 9.8, 11.5, 9.8, 11.2, 10.0, 12.5, 14.5, 16.0, 6.5, 1.0, 1.0, 1.0, 1.0],
            stage_tau_s: 0.11,
            stereo: [-0.30, 0.15, -0.35, 0.42, -0.45, 0.48, -0.50, 0.52, -0.50, 0.10, 0.0, 0.0, 0.0, 0.0],
        },
        MalletKind::Congas => ModalSpec {
            // Calibrated to VCSL CC0 Acoustic Congas (Tumba 137Hz / Conga 164Hz / Quinto 215Hz + Slap/FM):
            // Principal fundamental + rim cluster + 1.56x fifth + 2.08x/2.42x skin modes
            // + subtle 54 Hz sub-cavity (m=9); fixed ~78.5 Hz barrel Helmholtz cavity in coupled resonator.
            count: 10,
            ratios: [0.95, 1.00, 1.05, 1.56, 2.08, 2.42, 3.10, 3.95, 5.10, 0.36, 0.0, 0.0, 0.0, 0.0],
            amps: [0.22, 1.00, 0.18, 0.18, 0.062, 0.058, 0.044, 0.030, 0.018, 0.014, 0.0, 0.0, 0.0, 0.0],
            sigmas_early: [11.5, 10.5, 11.5, 11.5, 13.8, 15.0, 17.5, 21.0, 25.0, 10.5, 1.0, 1.0, 1.0, 1.0],
            sigmas_late: [8.0, 7.6, 8.0, 9.2, 11.0, 12.0, 14.0, 17.0, 20.0, 8.2, 1.0, 1.0, 1.0, 1.0],
            stage_tau_s: 0.12,
            stereo: [-0.18, 0.10, -0.20, 0.24, -0.26, 0.28, -0.30, 0.32, -0.30, 0.12, 0.0, 0.0, 0.0, 0.0],
        },
    }
}

/// One polyphonic modal voice (zero heap allocation).
#[derive(Clone)]
struct MalletVoice {
    active: bool,
    held: bool,
    note: u8,
    age: u64,
    vel: f64,
    base_f0: f64,
    pan_l: f64,
    pan_r: f64,

    // Modal bank: coupled-form complex phasors with two-stage decay
    n_modes: usize,
    ratios: [f64; MAX_MODES],
    base_sigmas: [f64; MAX_MODES],
    early_sigmas: [f64; MAX_MODES],
    late_sigmas: [f64; MAX_MODES],
    stage_tau_s: f64,
    voice_time_s: f64,
    last_stage_blend: f64,
    mode_gain: [f64; MAX_MODES],
    mode_stereo: [f64; MAX_MODES],
    re: [f64; MAX_MODES],
    im: [f64; MAX_MODES],
    cr: [f64; MAX_MODES],
    ci: [f64; MAX_MODES],

    // Coupled Helmholtz / box / air-cavity resonator (complex phasor)
    cav_re: f64,
    cav_im: f64,
    cav_cr: f64,
    cav_ci: f64,
    cav_ratio: f64,
    cav_sigma: f64,
    cav_gain: f64,
    cav_couple: f64,

    // Hertzian contact pulse state
    pulse_pos: usize,
    pulse_len: usize,
    pulse_amp: f64,

    // Nonlinear Hertzian lumped-mass mallet state (F = K * dx^alpha, alpha = 2.0)
    // Used by TubularBells so velocity naturally compresses contact time and excites upper modes.
    hammer_active: bool,
    hammer_pos: f64,
    hammer_vel: f64,
    hammer_k: f64,
    hammer_dt: f64,
    hammer_scale: f64,

    // Dual-band broadband contact knock / slap crack / high impact air / palm thump
    slap_env: f64,
    slap_decay: f64,
    slap_amp: f64,
    slap_bp: Biquad,
    air_env: f64,
    air_decay: f64,
    air_amp: f64,
    air_hp: Biquad,
    tail_env: f64,
    tail_decay: f64,
    tail_amp: f64,
    thump_env: f64,
    thump_decay: f64,
    thump_amp: f64,
    thump_lp: OnePole,
    stereo_spread: f64,

    // Membrane tension-stretch pitch drop (semitones)
    glide_st: f64,
    glide_decay: f64,

    // Nonlinear bronze shimmer bloom envelope
    bloom_energy: f64,
    bloom_gain: f64,

    // Damper / release damping state
    extra_damp: f64,
    release_damp_target: f64,

    // Per-note MPE & wear state
    note_bend_st: f64,
    poly_press: f64,
    note_timbre: f64,
    release_vel: f64,
    wear_tune_cents: f64,
    wear_buzz: f64,
    wear_buzz_thr: f64,
    motor_phase_off: f64,

    // Applied pitch/damping cache to avoid redundant trig
    last_pitch_ratio: f64,
    last_extra_damp: f64,
    silent_blocks: u32,
}

impl MalletVoice {
    fn new(fs: f64) -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            age: 0,
            vel: 0.0,
            base_f0: 261.6256,
            pan_l: 0.7071,
            pan_r: 0.7071,
            n_modes: 0,
            ratios: [0.0; MAX_MODES],
            base_sigmas: [1.0; MAX_MODES],
            early_sigmas: [1.0; MAX_MODES],
            late_sigmas: [1.0; MAX_MODES],
            stage_tau_s: 0.15,
            voice_time_s: 0.0,
            last_stage_blend: -1.0,
            mode_gain: [0.0; MAX_MODES],
            mode_stereo: [0.0; MAX_MODES],
            re: [0.0; MAX_MODES],
            im: [0.0; MAX_MODES],
            cr: [0.0; MAX_MODES],
            ci: [0.0; MAX_MODES],
            cav_re: 0.0,
            cav_im: 0.0,
            cav_cr: 0.0,
            cav_ci: 0.0,
            cav_ratio: 1.0,
            cav_sigma: 8.0,
            cav_gain: 0.0,
            cav_couple: 0.0,
            pulse_pos: 0,
            pulse_len: 0,
            pulse_amp: 0.0,
            hammer_active: false,
            hammer_pos: 0.0,
            hammer_vel: 0.0,
            hammer_k: 0.0,
            hammer_dt: 1.0 / (fs * 4.0),
            hammer_scale: 0.0,
            slap_env: 0.0,
            slap_decay: 0.99,
            slap_amp: 0.0,
            slap_bp: Biquad::bandpass_peak(fs, 2600.0, 0.8),
            air_env: 0.0,
            air_decay: 0.99,
            air_amp: 0.0,
            air_hp: Biquad::highpass(fs, 3600.0, 0.707),
            tail_env: 0.0,
            tail_decay: 0.999,
            tail_amp: 0.0,
            thump_env: 0.0,
            thump_decay: 0.99,
            thump_amp: 0.0,
            thump_lp: OnePole::new(),
            stereo_spread: 0.24,
            glide_st: 0.0,
            glide_decay: 0.99,
            bloom_energy: 0.0,
            bloom_gain: 0.0,
            extra_damp: 0.0,
            release_damp_target: 0.0,
            note_bend_st: 0.0,
            poly_press: 0.0,
            note_timbre: 0.5,
            release_vel: 0.5,
            wear_tune_cents: 0.0,
            wear_buzz: 0.0,
            wear_buzz_thr: 0.1,
            motor_phase_off: 0.0,
            last_pitch_ratio: 1.0,
            last_extra_damp: -1.0,
            silent_blocks: 0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.re = [0.0; MAX_MODES];
        self.im = [0.0; MAX_MODES];
        self.cav_re = 0.0;
        self.cav_im = 0.0;
        self.pulse_pos = 0;
        self.pulse_len = 0;
        self.hammer_active = false;
        self.hammer_pos = 0.0;
        self.hammer_vel = 0.0;
        self.slap_env = 0.0;
        self.air_env = 0.0;
        self.tail_env = 0.0;
        self.thump_env = 0.0;
        self.voice_time_s = 0.0;
        self.last_stage_blend = -1.0;
        self.glide_st = 0.0;
        self.bloom_energy = 0.0;
        self.extra_damp = 0.0;
        self.slap_bp.reset();
        self.air_hp.reset();
        self.thump_lp.reset();
        self.silent_blocks = 0;
    }

    fn trigger(
        &mut self,
        kind: MalletKind,
        note: u8,
        vel: f64,
        base_f0: f64,
        params: &MalletParams,
        soft_pedal: bool,
        wear: &Wear,
        fs: f64,
        age: u64,
    ) {
        let spec = modal_spec(kind);
        self.active = true;
        self.held = true;
        self.note = note;
        self.age = age;
        self.vel = vel;
        self.base_f0 = base_f0;
        self.n_modes = spec.count;
        self.silent_blocks = 0;
        self.extra_damp = 0.0;
        self.bloom_energy = 0.0;
        self.note_bend_st = 0.0;
        self.poly_press = 0.0;
        self.note_timbre = 0.5;
        self.release_vel = 0.5;

        // Keep existing modal energy on fast re-strikes of the same note,
        // otherwise clear cleanly for a fresh voice allocation.
        self.re = [0.0; MAX_MODES];
        self.im = [0.0; MAX_MODES];
        self.cav_re = 0.0;
        self.cav_im = 0.0;
        self.slap_bp.reset();
        self.air_hp.reset();
        self.thump_lp.reset();
        self.stage_tau_s = spec.stage_tau_s;
        self.voice_time_s = 0.0;
        self.last_stage_blend = -1.0;
        self.stereo_spread = match kind {
            MalletKind::TubularBells => 0.06,
            MalletKind::Congas => 0.14,
            MalletKind::Celesta => 0.24,
            MalletKind::Bongos => 0.34,
            MalletKind::Vibraphone => 0.38,
            MalletKind::Marimba => 0.68,
            MalletKind::Steelpan => 0.74,
        };

        // Stereo placement: keyboard spread for bars/plates, natural drum spread for hand percussion
        let pan = match kind {
            MalletKind::Bongos | MalletKind::Congas => {
                // Low drums slightly left, high drums slightly right
                ((note as f64 - 58.0) / 24.0).clamp(-0.45, 0.45)
            }
            _ => ((note as f64 - 60.0) / 36.0).clamp(-0.62, 0.62),
        };
        let ang = (pan + 1.0) * 0.25 * PI;
        self.pan_l = ang.cos();
        self.pan_r = ang.sin();
        self.motor_phase_off = (note as f64) * 0.17;

        // Deterministic 5-domain wear (skipped completely when mint for bit-identical output!)
        let (w_tune_cents, w_exc_shift, w_loss_mul, w_struct_spread, w_cav_q_mul, w_buzz) =
            if wear.is_mint() {
                (0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
            } else {
                let n = note as u32;
                let wt = wear.level(WearDomain::Tuning);
                let we = wear.level(WearDomain::Exciter);
                let wl = wear.level(WearDomain::Loss);
                let wn = wear.level(WearDomain::Noise);
                let ws = wear.level(WearDomain::Structure);

                let tune_c = wt * wear.part_gauss(n, 11) * 26.0;
                let exc_s = we * wear.part(n, 23) * 0.35;
                let fault = wear.fault(n, 37, WearDomain::Loss, 0.22);
                let loss_m = 1.0 + wl * (0.45 + 0.55 * (wear.part(n, 41) * 0.5 + 0.5)) + fault * 2.4;
                let spread = ws * 0.018;
                let cav_q = (1.0 - 0.55 * ws).max(0.35);
                let buzz = wn * (0.45 + 0.55 * (wear.part(n, 53) * 0.5 + 0.5));
                (tune_c, exc_s, loss_m, spread, cav_q, buzz)
            };

        self.wear_tune_cents = w_tune_cents;
        self.wear_buzz = w_buzz;
        self.wear_buzz_thr = (0.04 + 0.12 * (1.0 - vel)).max(0.02);

        // Effective hardness and strike position (CC 67 soft / una corda softens excitation)
        let soft_shift = if soft_pedal { -0.18 } else { 0.0 };
        let hardness = (params.mallet_hardness + w_exc_shift + soft_shift).clamp(0.0, 1.0);
        let pos = params.strike_pos.clamp(0.02, 0.98);
        let slap = params.slap_amount.clamp(0.0, 1.0);
        let damp_ctl = params.damping.clamp(0.0, 1.0);
        let is_calibrated_idiophone = matches!(
            kind,
            MalletKind::Marimba
                | MalletKind::Vibraphone
                | MalletKind::Celesta
                | MalletKind::Steelpan
                | MalletKind::TubularBells
        );

        // Hertzian contact pulse / lumped-mass nonlinear mallet setup
        if kind == MalletKind::TubularBells {
            // Nonlinear lumped-mass rawhide/brass mallet: F = K * dx^2.0 (alpha = 2.0).
            // With K ~ 1.4e12, contact duration is ~0.16ms (ff) .. ~0.40ms (pp),
            // so higher velocity naturally compresses contact time and excites upper
            // Timoshenko bending modes (n=5..11) without static filtered noise.
            self.pulse_len = 0;
            self.pulse_pos = 0;
            self.pulse_amp = 0.0;
            self.hammer_active = true;
            self.hammer_pos = 0.0;
            let v0 = 0.45 + 2.55 * vel.powf(1.20);
            self.hammer_vel = v0;
            self.hammer_k = (6.5e12 * (0.35 + 1.30 * hardness).powf(2.4)).clamp(5.0e11, 2.8e13);
            self.hammer_dt = 1.0 / (fs * 12.0);
            // Total impulse integral is 2 * v0; dividing by fs keeps momentum transfer
            // strictly sample-rate invariant and cleanly below soft-clipping ceiling.
            self.hammer_scale = 0.24 / fs;
        } else {
            self.hammer_active = false;
            self.hammer_pos = 0.0;
            self.hammer_vel = 0.0;
            let (tc_soft_ms, tc_hard_ms) = match kind {
                MalletKind::Marimba => (0.38, 0.15),
                MalletKind::Vibraphone => (0.38, 0.15),
                MalletKind::Celesta => (0.42, 0.16),
                MalletKind::Steelpan => (0.36, 0.14),
                MalletKind::Bongos => (2.6, 0.35),
                MalletKind::Congas => (4.0, 0.55),
                MalletKind::TubularBells => (0.4, 0.18),
            };
            let vel_shorten = (0.35 + 0.65 * vel).powf(-0.22);
            let slap_shorten = match kind {
                MalletKind::Bongos | MalletKind::Congas => 1.0 - 0.50 * slap * vel,
                _ => 1.0,
            };
            let tc_ms = (tc_soft_ms + (tc_hard_ms - tc_soft_ms) * hardness) * vel_shorten * slap_shorten;
            self.pulse_len = ((tc_ms * 0.001 * fs).round() as usize).clamp(4, (fs * 0.012) as usize);
            self.pulse_pos = 0;
            // Integral of sin^1.5(pi*u) over [0, 1] is ~0.556; dividing by pulse_len
            // keeps modal momentum transfer invariant to sample rate and pulse duration.
            self.pulse_amp = vel.powf(1.25) * 1.65 / (self.pulse_len as f64);
            if kind == MalletKind::Congas {
                // Studio gain-stage match for Congas (~-13.5 dBFS single note, matching Bongos/Rhodes)
                self.pulse_amp *= 1.65;
            }
        }

        // Pitch-dependent decay scaling (calibrated per acoustic family)
        let pitch_scale = match kind {
            MalletKind::Marimba => (base_f0 / 523.25).clamp(0.25, 6.0).powf(0.28),
            MalletKind::Vibraphone => (base_f0 / 261.63).clamp(0.4, 8.0).powf(0.26),
            MalletKind::Celesta => (base_f0 / 523.25).clamp(0.35, 6.0).powf(0.28),
            MalletKind::Steelpan => (base_f0 / 523.25).clamp(0.35, 6.0).powf(0.22),
            MalletKind::TubularBells => (base_f0 / 329.63).clamp(0.4, 6.0).powf(0.38),
            _ => (base_f0 / 440.0).clamp(0.15, 6.0).powf(0.42),
        };
        let damp_mul = if is_calibrated_idiophone {
            0.70 + 1.25 * damp_ctl
        } else {
            0.55 + 1.85 * damp_ctl
        };

        // Zone behavior for hand percussion (Open / Slap / Muted)
        let is_membrane = matches!(kind, MalletKind::Bongos | MalletKind::Congas);
        let slap_intensity = if is_membrane {
            (slap * (0.45 + 0.55 * vel) * (1.25 - 0.65 * pos)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mute_factor = if is_membrane {
            ((damp_ctl - 0.45).max(0.0) * 1.8).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Physical mallet-contact spectral cutoff (Hz) for calibrated idiophones
        let f_mallet = match kind {
            MalletKind::Marimba => {
                let base_fc = 5200.0 + 5400.0 * hardness + 3800.0 * (pos - 0.45).max(0.0);
                base_fc * (0.76 + 0.50 * vel)
            }
            MalletKind::Vibraphone => {
                let base_fc = 2600.0 + 5200.0 * hardness + 2400.0 * (pos - 0.45).max(0.0);
                base_fc * (0.42 + 1.05 * vel)
            }
            MalletKind::Celesta => {
                let base_fc = 6500.0 + 5500.0 * hardness;
                base_fc * (0.55 + 0.90 * vel)
            }
            MalletKind::Steelpan => {
                let base_fc = 4800.0 + 5200.0 * hardness + 3200.0 * (pos - 0.42);
                base_fc.max(1600.0) * (0.55 + 0.90 * vel)
            }
            MalletKind::TubularBells => {
                // Contact spectrum is shaped physically by the lumped-mass Hertzian hammer;
                // gentle high-frequency brass internal-friction rolloff above 12-20 kHz.
                (13_500.0 + 9_500.0 * hardness) * (0.72 + 0.50 * vel)
            }
            _ => 20_000.0,
        };

        // Precompute Timoshenko beam anchor for TubularBells:
        // omega_n = k_n^2 / sqrt(1 + gamma * k_n^2), with k_n = (n + 0.5) * pi.
        // Calibrated directly to studio C4/D4/C5 FLACs: gamma = 0.00018 * (f0/C4)^0.85
        // gives 0.63 : 1.22 : 2.005 : 2.96 : 4.08 : 5.35 : 6.75 : 8.27 : 9.89 : 11.59!
        let timo_gamma = 0.000185 * (base_f0 / 261.63).clamp(0.4, 6.0).powf(0.85);
        let timo_omega = |n: usize| -> f64 {
            let kn = (n as f64 + 0.5) * PI;
            let kn2 = kn * kn;
            kn2 / (1.0 + timo_gamma * kn2).sqrt()
        };
        let timo_w4 = timo_omega(4);

        // Configure each mode
        for m in 0..spec.count {
            let mut ratio = spec.ratios[m];
            // Pitch-dependent bar/tube dispersion & fixed cabinet/shell modes
            match kind {
                MalletKind::Marimba => {
                    let oct_above_c5 = (base_f0 / 523.25).log2();
                    if m == 1 {
                        ratio = (4.01 - 0.64 * oct_above_c5.max(0.0)).clamp(2.85, 4.03);
                    } else if m == 2 {
                        ratio = (8.38 - 2.10 * oct_above_c5).clamp(4.6, 9.6);
                    } else if m == 3 {
                        ratio = (12.57 - 3.17 * oct_above_c5.max(0.0)).clamp(6.8, 13.5);
                    } else if m == 8 {
                        // Rosewood frame / resonator-rail low resonance (~340 Hz)
                        ratio = (340.0 / base_f0).clamp(0.16, 1.5);
                    } else if m == 9 {
                        // Rosewood frame upper resonance (~680 Hz)
                        ratio = (680.0 / base_f0).clamp(0.32, 2.2);
                    }
                }
                MalletKind::Vibraphone => {
                    let oct_from_c4 = (base_f0 / 261.63).log2();
                    if m == 1 {
                        ratio = (4.00 - 0.14 * (oct_from_c4 - 1.2).max(0.0)).clamp(3.55, 4.03);
                    } else if m == 2 {
                        // Exact quadratic fit to Pianoteq C4 (9.64x), G4 (9.15x), C5 (8.02x)
                        let o = oct_from_c4.clamp(-0.8, 2.0);
                        ratio = (9.64 + 0.265 * o - 1.885 * o * o).clamp(6.2, 10.2);
                    } else if m == 3 {
                        ratio = (13.92 - 2.10 * oct_from_c4).clamp(9.0, 15.0);
                    }
                }
                MalletKind::Celesta => {
                    // Fixed wooden celesta cabinet resonances (~220 Hz and ~450 Hz)
                    if m == 6 {
                        ratio = (220.0 / base_f0).clamp(0.10, 0.90);
                    } else if m == 7 {
                        ratio = (450.0 / base_f0).clamp(0.20, 1.80);
                    }
                }
                MalletKind::Steelpan => {
                    // 7 sympathetic 55-gallon steel drum skirt & neighboring pan-bed modes
                    const PAN_BED_HZ: [f64; 7] = [142.0, 215.0, 460.0, 640.0, 960.0, 1650.0, 2900.0];
                    if m >= 7 {
                        ratio = (PAN_BED_HZ[m - 7] / base_f0).clamp(0.10, 6.0);
                    }
                }
                MalletKind::Bongos => {
                    // Fixed 48 Hz wooden shell-stand low-frequency floor mode
                    if m == 9 {
                        ratio = (48.0 / base_f0).clamp(0.12, 0.32);
                    }
                }
                MalletKind::Congas => {
                    // Fixed 52 Hz deep-barrel sub-cavity mode
                    if m == 9 {
                        ratio = (52.0 / base_f0).clamp(0.20, 0.50);
                    }
                }
                MalletKind::TubularBells => {
                    if m < 10 {
                        // Primary Timoshenko bending modes n = 2..=11
                        ratio = 2.005 * timo_omega(m + 2) / timo_w4;
                    } else if m == 10 {
                        // Upper bending mode n = 12 (~13.4x)
                        ratio = 2.005 * timo_omega(12) / timo_w4;
                    } else if m == 11 {
                        // High metallic shimmer mode n = 15 (~19.5x)
                        ratio = 2.005 * timo_omega(15) / timo_w4;
                    } else {
                        // Coupled orthogonal-polarization doublets for Strike Tone anchor modes n = 4, 5
                        const DOUBLET_N: [usize; 2] = [4, 5];
                        const DOUBLET_CENTS: [f64; 2] = [2.6, -3.2];
                        let d_idx = m - 12;
                        let base_r = 2.005 * timo_omega(DOUBLET_N[d_idx]) / timo_w4;
                        ratio = base_r * (DOUBLET_CENTS[d_idx] / 1200.0).exp2();
                    }
                }
            }
            if w_struct_spread > 0.0 && m > 0 {
                let jitter = wear.part(note as u32, 70 + m as u32);
                ratio *= 1.0 + w_struct_spread * jitter;
            }
            self.ratios[m] = ratio;

            let f_mode = base_f0 * ratio;

            // Spatial strike-position coupling & brightness tilt
            let mut amp = if is_calibrated_idiophone {
                if kind == MalletKind::TubularBells {
                    // Top-rim strike on a free-free brass tube excites all bending modes cleanly;
                    // shorter high-pitch tubes radiate lower n=2,3 modes more strongly and roll off higher n faster.
                    let roll = 1.0 / (1.0 + (f_mode / f_mallet).powf(2.0));
                    let h_tilt = ratio.max(0.5).powf((hardness - 0.65) * 0.45 + (vel - 0.80) * 0.35);
                    let pos_mod = 0.82 + 0.36 * (pos - 0.35);
                    let oct_c4 = (base_f0 / 261.63).log2().clamp(0.0, 2.0);
                    let pitch_bal = if m <= 1 {
                        0.80 + 1.45 * oct_c4
                    } else if m >= 5 && m < 12 {
                        (1.0 - 0.34 * oct_c4).max(0.35)
                    } else {
                        1.0
                    };
                    spec.amps[m] * roll * h_tilt * pos_mod.max(0.5) * pitch_bal
                } else if m == 0 {
                    // Fundamental (1.0x): slightly attenuated at extreme edge strikes
                    let extreme_edge = ((pos - 0.72).max(0.0) * (hardness - 0.65).max(0.0) * 6.0).min(0.65);
                    spec.amps[0] * (1.0 - extreme_edge)
                } else {
                    // Upper modes: smooth physical mallet-contact rolloff + strike-point brightness
                    let roll = 1.0 / (1.0 + (f_mode / f_mallet).powf(1.65));
                    let bright_drive = match kind {
                        MalletKind::Marimba => {
                            let h_tilt = ratio.powf((hardness - 0.48) * 0.48 + (vel - 0.65) * 0.40);
                            let edge_boost = 1.0 + 3.4 * (pos - 0.50).max(0.0).powf(1.4) * (0.35 + 0.65 * hardness);
                            let oct_c5 = (base_f0 / 523.25).log2();
                            let pitch_bal = if m == 1 {
                                // Arch-cut 4x overtone is fullest on low/mid bars and sweeter on high C6 bars
                                (1.0 - 0.28 * oct_c5).clamp(0.58, 1.18)
                            } else if m >= 8 {
                                // Rosewood frame resonances scale down naturally on high C6+ bars
                                (523.25 / base_f0).clamp(0.22, 1.25)
                            } else {
                                1.0
                            };
                            h_tilt * edge_boost * pitch_bal
                        }
                        MalletKind::Vibraphone => {
                            let h_tilt = ratio.powf((hardness - 0.48) * 0.45 + (vel - 0.62) * 1.10);
                            let edge_boost = 1.0 + 1.2 * (pos - 0.45).max(0.0);
                            // 4.0x overtone grows naturally with pitch (C4: -24 dB, G4: -8 dB, C5: -12 dB)
                            let oct = (base_f0 / 261.63).log2().max(0.0);
                            let pitch_4x = if m == 1 { 0.85 + 1.15 * oct.min(1.0) } else { 1.0 };
                            h_tilt * edge_boost * pitch_4x
                        }
                        MalletKind::Celesta => {
                            let h_tilt = ratio.powf((hardness - 0.46) * 0.30 + (vel - 0.65) * 0.52);
                            let edge_boost = 1.0 + 0.40 * (pos - 0.46);
                            h_tilt * edge_boost.max(0.65)
                        }
                        MalletKind::Steelpan => {
                            // Strong nonlinear velocity bloom & CC74 strike-point brightness;
                            // pitch-dependent harmonic contour: low pans (C4) have rich 3x/5x/6x/8x,
                            // while mid/high pans (G4/C5+) focus on the octave stack 1x : 2x : 4x : 8x
                            // with natural membrane rolloff above ~3.5 kHz.
                            let oct_c4 = (base_f0 / 261.63).log2().clamp(0.0, 2.0);
                            let h_tilt = ratio.max(0.6).powf((hardness - 0.50) * 0.32 + (vel - 0.60) * 0.85);
                            let edge_boost = (0.55 + 1.25 * pos).powf(if ratio >= 3.5 { 1.35 } else { 0.75 });
                            let odd_tame = if m == 1 {
                                // 2x is full on C4/G4 and gently sweeter on C5+
                                (1.0 - 0.45 * oct_c4).clamp(0.45, 1.05)
                            } else if m == 2 || m == 4 || m == 5 {
                                // 3x, 5x, 6x are prominent on C4 and recede smoothly on G4/C5+
                                (1.0 / (1.0 + (oct_c4 / 0.32).powf(2.6))).max(0.08)
                            } else if m == 3 {
                                // 4x is moderate on C4, strong on G4, sweet on C5
                                0.36 + 0.62 * (1.0 - (oct_c4 - 0.60).abs() * 1.4).clamp(0.0, 1.0)
                            } else if m == 6 {
                                // 8x shimmers strongly on C4/G4 and rolls off cleanly above 2.4 kHz
                                1.0 / (1.0 + (f_mode / 2400.0).powf(3.6))
                            } else {
                                1.0
                            };
                            let hi_tame = if m >= 2 && m <= 5 {
                                1.0 / (1.0 + (f_mode / 3800.0).powf(2.2))
                            } else {
                                1.0
                            };
                            h_tilt * edge_boost * odd_tame * hi_tame
                        }
                        _ => 1.0,
                    };
                    spec.amps[m] * roll * bright_drive
                }
            } else {
                let spatial = match kind {
                    MalletKind::Bongos => {
                        let is_fund = m <= 2;
                        if is_fund {
                            (0.55 + 0.55 * pos) * (1.0 - 0.35 * slap_intensity)
                        } else {
                            (0.55 + 0.65 * (1.0 - pos)) * (1.0 + 0.75 * slap_intensity)
                        }
                    }
                    MalletKind::Congas => {
                        let is_fund = m <= 2;
                        let size_s = (155.0 / base_f0.clamp(100.0, 320.0)).powf(1.3).clamp(0.35, 1.55);
                        if m == 9 {
                            // Sub-cavity scales down naturally on smaller Quinto shells
                            size_s
                        } else if is_fund {
                            // Finger-muted slap strongly damps fundamental while keeping 78 Hz barrel cavity
                            (0.65 + 0.45 * pos) * (1.0 - 0.78 * slap_intensity)
                        } else {
                            (0.45 + 0.65 * (1.0 - pos)) * (1.0 + 0.30 * slap_intensity) * size_s.powf(0.4)
                        }
                    }
                    _ => 1.0,
                };
                let tilt = (ratio.max(0.5)).powf((hardness - 0.45) * 0.85 + (vel - 0.5) * 0.35);
                spec.amps[m] * spatial * tilt
            };
            if kind == MalletKind::TubularBells && (3..9).contains(&m) {
                // Upper bronze modes bloom gently with bronze bloom control without overpowering 2x/3x
                amp *= 0.90 + 0.22 * params.bloom;
            }
            self.mode_gain[m] = amp;
            self.mode_stereo[m] = spec.stereo[m];

            let mut sig_e = spec.sigmas_early[m] * pitch_scale * damp_mul * w_loss_mul;
            let mut sig_l = spec.sigmas_late[m] * pitch_scale * damp_mul * w_loss_mul;
            if is_membrane {
                let m_mul = 1.0 + 1.8 * mute_factor + 0.45 * slap_intensity;
                sig_e *= m_mul;
                sig_l *= m_mul;
            }
            self.early_sigmas[m] = sig_e.max(0.18);
            self.late_sigmas[m] = sig_l.max(0.18);
            self.base_sigmas[m] = self.early_sigmas[m];
        }

        // Coupled Helmholtz / wooden box / air-cavity resonator
        let res_amt = params.resonator.clamp(0.0, 1.0);
        match kind {
            MalletKind::Marimba => {
                self.cav_ratio = 1.0;
                self.cav_sigma = (12.5 * pitch_scale / w_cav_q_mul).clamp(4.5, 32.0);
                self.cav_gain = 0.44 * res_amt;
            }
            MalletKind::Vibraphone => {
                self.cav_ratio = 1.0;
                self.cav_sigma = (1.35 * pitch_scale / w_cav_q_mul).clamp(0.55, 14.0);
                self.cav_gain = 0.36 * res_amt;
            }
            MalletKind::Celesta => {
                self.cav_ratio = 1.0;
                self.cav_sigma = (1.85 * pitch_scale / w_cav_q_mul).clamp(0.8, 16.0);
                self.cav_gain = 0.82 * res_amt;
            }
            MalletKind::Steelpan => {
                // Concave steel pan skirt / drum-shell air cavity near fundamental
                self.cav_ratio = 1.0;
                self.cav_sigma = (5.8 * pitch_scale / w_cav_q_mul).clamp(2.2, 24.0);
                self.cav_gain = 0.36 * res_amt;
            }
            MalletKind::TubularBells => {
                // Hollow brass tube air-column resonance aligned to mode 4 (2.005x),
                // reinforcing the Strike Tone anchor rather than a fake 1.0x fundamental.
                self.cav_ratio = 2.005;
                self.cav_sigma = (0.95 * pitch_scale / w_cav_q_mul).clamp(0.35, 10.0);
                self.cav_gain = 0.34 * res_amt;
            }
            MalletKind::Bongos => {
                // Open-bottom conical wooden shell resonance (tight, clean sub-fundamental warmth)
                self.cav_ratio = 0.72;
                self.cav_sigma = (14.0 / w_cav_q_mul).clamp(6.0, 40.0);
                self.cav_gain = 0.15 * res_amt * (1.0 - 0.3 * slap_intensity);
            }
            MalletKind::Congas => {
                // Fixed ~78.5 Hz deep-barrel Helmholtz air-cavity boom (scales naturally from Tumba to Quinto;
                // rises prominently on finger-muted slap where fundamental is damped)
                let size_scale = (155.0 / base_f0.clamp(100.0, 320.0)).powf(1.40).clamp(0.35, 1.55);
                self.cav_ratio = (78.5 / base_f0).clamp(0.32, 0.65);
                self.cav_sigma = (12.0 / w_cav_q_mul).clamp(4.0, 28.0);
                self.cav_gain = (0.44 * size_scale + 0.58 * slap_intensity) * res_amt;
            }
        }
        // Sample-rate invariant bar->cavity coupling (unity resonant transfer at f0)
        self.cav_couple = (1.15 * self.cav_sigma / fs).clamp(0.0, 0.05);

        // Dual-band broadband contact knock / slap crack + high-frequency impact air
        // + subtle acoustic body/frame sympathetic tail filling inter-partial valleys.
        let (slap_fc, slap_q, slap_tau_ms, slap_a, air_fc, air_tau_ms, air_a, tail_tau_ms, tail_a): (
            f64, f64, f64, f64, f64, f64, f64, f64, f64,
        ) =
            match kind {
                MalletKind::Marimba => (
                    1850.0 + 1500.0 * hardness,
                    0.48,
                    16.0,
                    0.34 * (0.45 + 0.55 * hardness) * vel,
                    5000.0,
                    8.0,
                    0.024 * (0.35 + 0.65 * hardness) * vel,
                    120.0,
                    0.028 * vel,
                ),
                MalletKind::Vibraphone => (
                    340.0 + 280.0 * hardness,
                    0.35,
                    26.0,
                    0.44 * (0.35 + 0.65 * hardness) * vel,
                    6500.0,
                    7.0,
                    0.012 * (0.30 + 0.70 * hardness) * vel,
                    145.0,
                    0.0075 * vel,
                ),
                MalletKind::Celesta => (
                    360.0 + 350.0 * hardness,
                    0.35,
                    26.0,
                    0.32 * (0.35 + 0.65 * hardness) * vel,
                    4800.0,
                    7.5,
                    0.012 * (0.30 + 0.70 * hardness) * vel,
                    135.0,
                    0.012 * vel,
                ),
                MalletKind::Steelpan => (
                    420.0 + 480.0 * hardness,
                    0.34,
                    24.0,
                    0.32 * (0.40 + 0.60 * hardness) * vel,
                    3800.0,
                    8.0,
                    0.014 * (0.35 + 0.65 * hardness) * vel,
                    280.0,
                    0.155 * vel,
                ),
                MalletKind::TubularBells => {
                    let air_pitch = (261.63 / base_f0).clamp(0.30, 1.25);
                    (
                        1050.0 + 700.0 * hardness,
                        0.35,
                        26.0,
                        0.18 * (0.35 + 0.65 * hardness) * vel,
                        6800.0,
                        220.0,
                        0.068 * air_pitch * (0.35 + 0.65 * hardness) * vel,
                        420.0,
                        0.110 * vel,
                    )
                }
                MalletKind::Bongos => (
                    1400.0 + 850.0 * slap_intensity,
                    0.62,
                    16.0 + 5.0 * (1.0 - slap_intensity),
                    (0.42 + 0.36 * slap_intensity) * vel,
                    4600.0,
                    10.0,
                    (0.002 + 0.011 * slap_intensity) * vel,
                    110.0,
                    0.072 * vel,
                ),
                MalletKind::Congas => {
                    let size_s = (165.0 / base_f0.clamp(100.0, 320.0)).powf(1.85).clamp(0.32, 2.05);
                    (
                        440.0 + 440.0 * slap_intensity,
                        0.50,
                        20.0 + 5.0 * (1.0 - slap_intensity),
                        (0.36 + 0.38 * slap_intensity) * vel * size_s.powf(0.65),
                        3800.0,
                        20.0,
                        (0.0045 + 0.009 * slap_intensity) * vel * size_s,
                        130.0,
                        0.095 * vel * size_s,
                    )
                }
            };
        self.slap_bp = Biquad::bandpass_peak(fs, slap_fc.min(fs * 0.44), slap_q);
        self.slap_env = if slap_a > 0.0 { 1.0 } else { 0.0 };
        self.slap_decay = (-1.0 / (fs * slap_tau_ms * 0.001)).exp();
        self.slap_amp = slap_a;

        self.air_hp = Biquad::highpass(fs, air_fc.min(fs * 0.44), 0.707);
        self.air_env = if air_a > 0.0 { 1.0 } else { 0.0 };
        self.air_decay = (-1.0 / (fs * air_tau_ms * 0.001)).exp();
        self.air_amp = air_a;

        self.tail_env = if tail_a > 0.0 { 1.0 } else { 0.0 };
        self.tail_decay = (-1.0 / (fs * tail_tau_ms * 0.001)).exp();
        self.tail_amp = tail_a;

        // Low-frequency palm/hammer/frame thump
        let (thump_fc, thump_tau_ms, thump_a) = match kind {
            MalletKind::Congas => (125.0 + 40.0 * vel, 18.0, 0.24 * vel * (0.5 + 0.5 * pos)),
            MalletKind::Bongos => (195.0 + 60.0 * vel, 12.0, 0.16 * vel * (0.4 + 0.6 * pos)),
            MalletKind::TubularBells => (280.0, 12.0, 0.025 * vel),
            MalletKind::Celesta => (135.0, 22.0, 0.38 * vel),
            MalletKind::Steelpan => (170.0, 18.0, 0.20 * vel),
            MalletKind::Marimba => (280.0, 15.0, 0.28 * vel * (523.25 / base_f0).clamp(0.28, 1.25)),
            MalletKind::Vibraphone => (210.0, 16.0, 0.24 * vel),
        };
        self.thump_lp.set_cutoff(fs, thump_fc);
        self.thump_env = if thump_a > 0.0 { 1.0 } else { 0.0 };
        self.thump_decay = (-1.0 / (fs * thump_tau_ms * 0.001)).exp();
        self.thump_amp = thump_a;

        // Membrane tension-stretch pitch drop (calibrated to VCSL CC0: ~1.15st/14ms bongo, ~1.0-4.0st/12ms conga)
        if is_membrane && params.pitch_glide > 1e-4 {
            let max_st = if kind == MalletKind::Congas {
                1.1 + 3.4 * slap_intensity
            } else {
                1.4 + 1.2 * (1.0 - slap_intensity)
            };
            self.glide_st = max_st * params.pitch_glide * vel.powf(1.25);
            let tau_s = if kind == MalletKind::Congas { 0.012 } else { 0.014 };
            self.glide_decay = (-(CTRL_BLOCK as f64) / (fs * tau_s)).exp();
        } else {
            self.glide_st = 0.0;
            self.glide_decay = 0.0;
        }

        // Nonlinear bronze / steel shimmer bloom (sample-rate invariant energy transfer)
        self.bloom_gain = match kind {
            MalletKind::TubularBells => params.bloom * 18.0 * (0.45 + 0.55 * vel) / fs,
            MalletKind::Steelpan => params.bloom * 8.5 * (0.35 + 0.65 * vel) / fs,
            MalletKind::Vibraphone | MalletKind::Celesta => params.bloom * 3.5 * vel / fs,
            _ => params.bloom * 1.2 * vel / fs,
        };

        // Release damper rate when key is released without sustain pedal
        self.release_damp_target = match kind {
            MalletKind::Vibraphone => 18.0,
            MalletKind::Celesta => 22.0,
            MalletKind::TubularBells => 14.0,
            MalletKind::Marimba => 0.0,
            MalletKind::Steelpan | MalletKind::Bongos | MalletKind::Congas => 0.0,
        };

        self.last_pitch_ratio = -1.0;
        self.last_extra_damp = -1.0;
        self.update_coefficients(1.0, fs);
    }

    /// Recompute complex-phasor rotation coefficients `(cr, ci)` when pitch or damping changes.
    fn update_coefficients(&mut self, global_pitch_ratio: f64, fs: f64) {
        let total_st = self.note_bend_st + self.glide_st + self.wear_tune_cents / 100.0;
        let pitch_ratio = global_pitch_ratio * (total_st / 12.0).exp2();

        let stage_blend = (-self.voice_time_s / self.stage_tau_s.max(0.02)).exp();
        if (pitch_ratio - self.last_pitch_ratio).abs() < 1e-6
            && (self.extra_damp - self.last_extra_damp).abs() < 1e-4
            && (stage_blend - self.last_stage_blend).abs() < 0.02
        {
            return;
        }
        self.last_pitch_ratio = pitch_ratio;
        self.last_extra_damp = self.extra_damp;
        self.last_stage_blend = stage_blend;

        let nyq = 0.45 * fs;
        let f0 = self.base_f0 * pitch_ratio;

        for m in 0..self.n_modes {
            let f = f0 * self.ratios[m];
            if f > 8.0 && f < nyq {
                let two_stage = self.late_sigmas[m]
                    + (self.early_sigmas[m] - self.late_sigmas[m]) * stage_blend;
                self.base_sigmas[m] = two_stage;
                let sigma = two_stage + self.extra_damp * (1.0 + 0.15 * m as f64);
                let r = (-sigma / fs).exp().clamp(0.0, 0.999_999);
                let w = TWO_PI * f / fs;
                self.cr[m] = r * w.cos();
                self.ci[m] = r * w.sin();
            } else {
                self.cr[m] = 0.0;
                self.ci[m] = 0.0;
            }
        }

        let fc = f0 * self.cav_ratio;
        if self.cav_gain > 1e-6 && fc > 8.0 && fc < nyq {
            let sigma = self.cav_sigma + self.extra_damp * 0.7;
            let r = (-sigma / fs).exp().clamp(0.0, 0.999_999);
            let w = TWO_PI * fc / fs;
            self.cav_cr = r * w.cos();
            self.cav_ci = r * w.sin();
        } else {
            self.cav_cr = 0.0;
            self.cav_ci = 0.0;
        }
    }

    /// Control-rate update every `CTRL_BLOCK` samples.
    fn control_tick(
        &mut self,
        kind: MalletKind,
        sustain_pedal: bool,
        global_pitch_ratio: f64,
        channel_press: f64,
        fs: f64,
    ) {
        // Advance two-stage modal decay clock
        self.voice_time_s += CTRL_BLOCK as f64 / fs;

        // Decay tension-stretch pitch drop
        if self.glide_st.abs() > 1e-4 {
            self.glide_st *= self.glide_decay;
        } else {
            self.glide_st = 0.0;
        }

        // Damper bar / release damping (respects CC 64 Sustain Pedal & MPE release velocity)
        let mut damp_tgt = if !self.held && !sustain_pedal {
            self.release_damp_target * (0.5 + self.release_vel)
        } else {
            0.0
        };

        // Hand pressure on membranes adds slight palm muting + pitch bend
        let press = channel_press.max(self.poly_press);
        let mut press_pitch_mul = 1.0;
        if matches!(kind, MalletKind::Bongos | MalletKind::Congas) && press > 1e-4 {
            press_pitch_mul = (press * 2.5 / 12.0).exp2();
            damp_tgt += press * 8.0;
        }

        self.extra_damp += (damp_tgt - self.extra_damp) * 0.18;
        self.update_coefficients(global_pitch_ratio * press_pitch_mul, fs);

        // Auto-retire voice once modal energy drops below -115 dB
        if !self.hammer_active && self.pulse_pos >= self.pulse_len {
            let mut energy = self.cav_re * self.cav_re + self.cav_im * self.cav_im;
            for m in 0..self.n_modes {
                energy += self.re[m] * self.re[m] + self.im[m] * self.im[m];
            }
            if energy < 1e-12
                && self.slap_env < 1e-5
                && self.air_env < 1e-5
                && self.tail_env < 1e-5
                && self.thump_env < 1e-5
            {
                self.silent_blocks += 1;
                if self.silent_blocks > 6 {
                    self.active = false;
                }
            } else {
                self.silent_blocks = 0;
            }
        }
    }

    /// Process one sample and return `(left, right)`.
    #[inline]
    fn process_sample(
        &mut self,
        kind: MalletKind,
        noise: f64,
        motor_phase: f64,
        motor_depth: f64,
    ) -> (f64, f64) {
        // 1. Excitation: Nonlinear Hertzian lumped-mass mallet (TubularBells)
        //    or velocity-shortened Hertzian contact pulse F(t) = A * sin^1.5(pi * t / Tc)
        let exc = if self.hammer_active {
            // 12x oversampled symplectic Euler integration of F = K * dx^2.0
            let mut f_avg = 0.0;
            let tube_disp = (self.im[2] + self.im[3]) * 0.00002;
            for _ in 0..12 {
                let dx = (self.hammer_pos - tube_disp).max(0.0);
                let f = self.hammer_k * dx * dx;
                self.hammer_vel -= f * self.hammer_dt;
                self.hammer_pos += self.hammer_vel * self.hammer_dt;
                f_avg += f;
                if self.hammer_pos <= tube_disp && self.hammer_vel < 0.0 {
                    self.hammer_active = false;
                    break;
                }
            }
            (f_avg / 12.0) * self.hammer_scale
        } else if self.pulse_pos < self.pulse_len {
            let u = (self.pulse_pos as f64 + 0.5) / self.pulse_len as f64;
            let s = (PI * u).sin().max(0.0);
            self.pulse_pos += 1;
            self.pulse_amp * s * s.sqrt()
        } else {
            0.0
        };

        // 2. Step coupled-form complex-phasor modal bank
        let mut mono_sum = 0.0;
        let mut side_sum = 0.0;
        let mut low_energy = 0.0;

        for m in 0..self.n_modes {
            let mut drive = exc * self.mode_gain[m];
            // Nonlinear shimmer bloom: energy from lower modes feeds upper modes
            if self.bloom_gain > 0.0 && m >= 4 {
                let bloom_drive = self.bloom_energy * self.bloom_gain * (0.25 + 0.75 * noise);
                drive += bloom_drive * self.mode_gain[m];
            }
            let nr = self.cr[m] * self.re[m] - self.ci[m] * self.im[m] + drive;
            let ni = self.ci[m] * self.re[m] + self.cr[m] * self.im[m];
            self.re[m] = nr;
            self.im[m] = ni;

            let y = ni; // sine-phase output starts smoothly from 0 on impulse
            mono_sum += y;
            side_sum += y * self.mode_stereo[m];
            if m < 4 {
                low_energy += nr * nr + ni * ni;
            }
        }

        // Smooth nonlinear shimmer bloom envelope
        if self.bloom_gain > 0.0 {
            let target = low_energy.sqrt().min(1.5);
            self.bloom_energy += (target - self.bloom_energy) * 0.0004;
        }

        // 3. Coupled Helmholtz / box / air-cavity resonator
        let mut cav_out = 0.0;
        if self.cav_gain > 1e-6 {
            let cav_in = (exc * 0.30 + self.im[0] * self.cav_couple) * self.cav_gain;
            let nr = self.cav_cr * self.cav_re - self.cav_ci * self.cav_im + cav_in;
            let ni = self.cav_ci * self.cav_re + self.cav_cr * self.cav_im;
            self.cav_re = nr;
            self.cav_im = ni;
            cav_out = ni;
        }

        // 4. Vibraphone motorized butterfly-valve tremolo fan
        if kind == MalletKind::Vibraphone && motor_depth > 1e-4 {
            // Butterfly valve opens & closes the resonator tube twice per revolution
            let valve = 0.5 + 0.5 * (motor_phase + self.motor_phase_off).cos();
            let cav_mod = 1.0 - motor_depth * 0.85 * (1.0 - valve);
            let bar_mod = 1.0 - motor_depth * 0.30 * (1.0 - valve);
            cav_out *= cav_mod;
            mono_sum *= bar_mod;
        }

        // 5. Dual-band broadband contact knock / slap crack / impact air / palm thump
        let mut trans = 0.0;
        let mut trans_side = 0.0;
        if self.slap_env > 1e-5 || self.tail_env > 1e-5 {
            let bp = self.slap_bp.process(noise);
            if self.slap_env > 1e-5 {
                let s = bp * self.slap_env * self.slap_amp;
                trans += s;
                trans_side += s * 0.35;
                self.slap_env *= self.slap_decay;
            }
            if self.tail_env > 1e-5 {
                let t = bp * self.tail_env * self.tail_amp;
                trans += t;
                trans_side -= t * 0.45;
                self.tail_env *= self.tail_decay;
            }
        }
        if self.air_env > 1e-5 {
            let a = self.air_hp.process(noise) * self.air_env * self.air_amp;
            trans += a;
            trans_side += a * 0.30;
            self.air_env *= self.air_decay;
        }
        if self.thump_env > 1e-5 {
            trans += self.thump_lp.process(self.thump_env) * self.thump_amp;
            self.thump_env *= self.thump_decay;
        }

        let mut sig = (mono_sum + cav_out + trans) * 0.24;

        // 6. Wear mechanical buzz / rattle (inactive when mint)
        if self.wear_buzz > 0.0 {
            let over = sig.abs() - self.wear_buzz_thr;
            if over > 0.0 {
                sig += over * self.wear_buzz * 0.35 * noise;
            }
        }

        let side = (side_sum * self.stereo_spread + trans_side * self.stereo_spread) * 0.24;
        let l = sig * self.pan_l + side;
        let r = sig * self.pan_r - side;
        (l, r)
    }
}

/// 16-voice Tuned Mallet & Hand Percussion physical modeling synthesizer.
pub struct MalletSynth {
    kind: MalletKind,
    fs: f64,
    params: MalletParams,
    voices: Vec<MalletVoice>,
    age_counter: u64,
    ctrl_countdown: usize,

    // MIDI & Tuning state
    sustain_pedal: bool,
    soft_pedal: bool,
    a4_hz: f64,
    micro_cents: [f64; 12],
    pitch_bend_st: f64,
    bend_range: f64,
    channel_press: f64,

    // Vibraphone butterfly-valve motor shaft phase
    motor_phase: f64,

    // Deterministic wear & PRNG
    wear: Wear,
    rng: Rng,

    // Output stage: per-instrument calibrated 3-band body/resonator shaping EQ
    body_eq_l: [Biquad; 3],
    body_eq_r: [Biquad; 3],
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    reverb: StageAmbience,
}

fn body_eq_for(kind: MalletKind, fs: f64) -> [Biquad; 3] {
    match kind {
        MalletKind::Marimba => [
            Biquad::peaking(fs, 260.0, 0.72, 2.8),
            Biquad::peaking(fs, 2100.0, 0.80, 1.0),
            Biquad::high_shelf(fs, 5200.0, 0.85, 0.0),
        ],
        MalletKind::Vibraphone => [
            Biquad::peaking(fs, 400.0, 0.77, -6.5),
            Biquad::peaking(fs, 3680.0, 1.15, 6.5),
            Biquad::high_shelf(fs, 1400.0, 0.85, -4.0),
        ],
        MalletKind::Celesta => [
            Biquad::peaking(fs, 130.0, 0.70, 5.5),
            Biquad::peaking(fs, 2600.0, 0.90, -5.5),
            Biquad::peaking(fs, 5300.0, 0.90, 6.5),
        ],
        MalletKind::Steelpan => [
            Biquad::peaking(fs, 210.0, 0.68, 3.8),
            Biquad::peaking(fs, 1650.0, 0.72, 2.2),
            Biquad::high_shelf(fs, 4600.0, 0.80, -4.5),
        ],
        MalletKind::TubularBells => [
            Biquad::peaking(fs, 240.0, 0.62, 2.2),
            Biquad::peaking(fs, 1050.0, 0.75, 2.4),
            Biquad::high_shelf(fs, 4800.0, 0.85, 4.8),
        ],
        MalletKind::Bongos => [
            Biquad::peaking(fs, 105.0, 0.65, 5.5),
            Biquad::peaking(fs, 610.0, 1.00, -3.2),
            Biquad::high_shelf(fs, 3200.0, 0.85, -14.5),
        ],
        MalletKind::Congas => [
            Biquad::peaking(fs, 96.0, 0.95, 6.2),
            Biquad::peaking(fs, 580.0, 0.90, 2.8),
            Biquad::high_shelf(fs, 1350.0, 0.68, -7.2),
        ],
    }
}

impl MalletSynth {
    pub fn new(kind: MalletKind, fs: f64, seed: u64) -> Self {
        let fs = fs.max(8_000.0);
        let params = MalletParams::defaults_for(kind);
        let voices = (0..MAX_VOICES).map(|_| MalletVoice::new(fs)).collect();
        let mut s = Self {
            kind,
            fs,
            params,
            voices,
            age_counter: 0,
            ctrl_countdown: 0,
            sustain_pedal: false,
            soft_pedal: false,
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            pitch_bend_st: 0.0,
            bend_range: 2.0,
            channel_press: 0.0,
            motor_phase: 0.0,
            wear: Wear::default(),
            rng: Rng::new(seed ^ 0x51A7_E701),
            body_eq_l: body_eq_for(kind, fs),
            body_eq_r: body_eq_for(kind, fs),
            dc_l: DcBlocker::new(fs, 18.0),
            dc_r: DcBlocker::new(fs, 18.0),
            reverb: StageAmbience::new(fs),
        };
        s.sync_reverb();
        s
    }

    pub fn kind(&self) -> MalletKind {
        self.kind
    }

    pub fn params(&self) -> &MalletParams {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut MalletParams {
        &mut self.params
    }

    fn sync_reverb(&mut self) {
        self.reverb.amount = self.params.room.clamp(0.0, 1.0) * 0.82;
        self.reverb.room_size = 0.35 + self.params.room_size.clamp(0.0, 1.0) * 1.15;
        self.reverb.damping = match self.kind {
            MalletKind::TubularBells | MalletKind::Celesta => 0.38,
            MalletKind::Vibraphone => 0.45,
            _ => 0.56,
        };
        self.reverb.update();
    }

    #[inline]
    fn note_hz(&self, note: u8) -> f64 {
        let pc = (note % 12) as usize;
        let semi = (note as f64 - 69.0) + self.micro_cents[pc] / 100.0;
        self.a4_hz * (semi / 12.0).exp2()
    }

    fn allocate_voice(&self, note: u8) -> usize {
        // 1. Prefer an inactive voice
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        // 2. Steal oldest voice on the same note if present
        if let Some((i, _)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.note == note)
            .min_by_key(|(_, v)| v.age)
        {
            return i;
        }
        // 3. Steal oldest released voice, else oldest active voice
        self.voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| (v.held, v.age))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Convenience stereo render method matching the rest of the suite.
    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render(out_l, out_r);
    }
}

impl PmsInstrument for MalletSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.01, 1.0);
        let f0 = self.note_hz(note);
        let idx = self.allocate_voice(note);
        self.age_counter = self.age_counter.wrapping_add(1);
        let age = self.age_counter;
        self.voices[idx].trigger(
            self.kind,
            note,
            vel,
            f0,
            &self.params,
            self.soft_pedal,
            &self.wear,
            self.fs,
            age,
        );
    }

    fn note_off(&mut self, note: u8) {
        self.note_off_velocity(note, 64);
    }

    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        let rel_vel = (velocity as f64 / 127.0).clamp(0.0, 1.0);
        for v in &mut self.voices {
            if v.active && v.held && v.note == note {
                v.held = false;
                v.release_vel = rel_vel;
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                self.sustain_pedal = value >= 64;
            }
            67 => {
                self.soft_pedal = value >= 64;
            }
            20 => {
                self.set_control("strike_pos", norm);
            }
            120 | 123 => {
                self.panic();
            }
            _ => {
                for spec in MALLET_CONTROLS {
                    if spec.cc == Some(cc) {
                        self.set_control(spec.id, norm);
                        return;
                    }
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = (value_14bit.min(16383) as f64 - 8192.0) / 8192.0;
        self.pitch_bend_st = norm * self.bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones.clamp(0.0, 48.0);
    }

    fn channel_pressure(&mut self, v: f64) {
        self.channel_press = v.clamp(0.0, 1.0);
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        let p = v.clamp(0.0, 1.0);
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.poly_press = p;
            }
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_st = semitones;
            }
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        let t = v.clamp(0.0, 1.0);
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_timbre = t;
            }
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        MALLET_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "mallet_hardness" => self.params.mallet_hardness = v,
            "strike_pos" => self.params.strike_pos = v,
            "resonator" => self.params.resonator = v,
            "damping" => self.params.damping = v,
            "motor_speed" => self.params.motor_speed = v,
            "motor_depth" => self.params.motor_depth = v,
            "slap_amount" => self.params.slap_amount = v,
            "pitch_glide" => self.params.pitch_glide = v,
            "bloom" => self.params.bloom = v,
            "room" => {
                self.params.room = v;
                self.sync_reverb();
            }
            "room_size" => {
                self.params.room_size = v;
                self.sync_reverb();
            }
            "volume" => self.params.volume = v,
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        Some(match id {
            "mallet_hardness" => self.params.mallet_hardness,
            "strike_pos" => self.params.strike_pos,
            "resonator" => self.params.resonator,
            "damping" => self.params.damping,
            "motor_speed" => self.params.motor_speed,
            "motor_depth" => self.params.motor_depth,
            "slap_amount" => self.params.slap_amount,
            "pitch_glide" => self.params.pitch_glide,
            "bloom" => self.params.bloom,
            "room" => self.params.room,
            "room_size" => self.params.room_size,
            "volume" => self.params.volume,
            _ => return None,
        })
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(220.0, 880.0);
        for i in 0..self.voices.len() {
            if self.voices[i].active {
                let f0 = self.note_hz(self.voices[i].note);
                self.voices[i].base_f0 = f0;
            }
        }
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
        for i in 0..self.voices.len() {
            if self.voices[i].active {
                let f0 = self.note_hz(self.voices[i].note);
                self.voices[i].base_f0 = f0;
            }
        }
    }

    fn panic(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.sustain_pedal = false;
        self.soft_pedal = false;
        self.channel_press = 0.0;
        for b in &mut self.body_eq_l {
            b.reset();
        }
        for b in &mut self.body_eq_r {
            b.reset();
        }
        self.dc_l.reset();
        self.dc_r.reset();
        self.reverb = StageAmbience::new(self.fs);
        self.sync_reverb();
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let master_gain = self.params.volume * self.params.volume * 1.45;
        let global_pitch_ratio = (self.pitch_bend_st / 12.0).exp2();

        // Vibraphone butterfly-valve motor shaft rate (0.5..10.0 Hz, 2 cycles per revolution)
        let motor_hz = 0.5 + self.params.motor_speed * 9.5;
        let motor_inc = TWO_PI * motor_hz / self.fs;
        let motor_depth = (self.params.motor_depth + self.channel_press * 0.25).clamp(0.0, 1.0);

        for i in 0..n {
            if self.ctrl_countdown == 0 {
                self.ctrl_countdown = CTRL_BLOCK;
                for v in &mut self.voices {
                    if v.active {
                        v.control_tick(
                            self.kind,
                            self.sustain_pedal,
                            global_pitch_ratio,
                            self.channel_press,
                            self.fs,
                        );
                    }
                }
            }
            self.ctrl_countdown -= 1;

            self.motor_phase += motor_inc;
            if self.motor_phase >= TWO_PI {
                self.motor_phase -= TWO_PI;
            }

            let noise = self.rng.next_bipolar();
            let mut sum_l = 0.0;
            let mut sum_r = 0.0;

            for v in &mut self.voices {
                if v.active {
                    let (vl, vr) =
                        v.process_sample(self.kind, noise, self.motor_phase, motor_depth);
                    sum_l += vl;
                    sum_r += vr;
                }
            }

            let mut eq_l = sum_l;
            let mut eq_r = sum_r;
            for b in &mut self.body_eq_l {
                eq_l = b.process(eq_l);
            }
            for b in &mut self.body_eq_r {
                eq_r = b.process(eq_r);
            }

            let (amb_l, amb_r) = self.reverb.process_stereo(eq_l, eq_r);
            let dl = self.dc_l.process(amb_l * master_gain);
            let dr = self.dc_r.process(amb_r * master_gain);

            // Soft-limiting output ceiling strictly bounded in [-1.0, 1.0]
            out_l[i] = dl.tanh() as f32;
            out_r[i] = dr.tanh() as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    const ALL_KINDS: [(MalletKind, u8, &str); 7] = [
        (MalletKind::Marimba, 60, "Marimba"),
        (MalletKind::Vibraphone, 64, "Vibraphone"),
        (MalletKind::Celesta, 72, "Celesta"),
        (MalletKind::Steelpan, 72, "Steelpan"),
        (MalletKind::TubularBells, 60, "TubularBells"),
        (MalletKind::Bongos, 67, "Bongos"),
        (MalletKind::Congas, 55, "Congas"),
    ];

    #[test]
    fn all_six_models_are_audible_finite_and_bounded() {
        for &(kind, note, name) in &ALL_KINDS {
            for &fs in &[48_000.0, 96_000.0] {
                let mut synth = MalletSynth::new(kind, fs, 42);
                synth.note_on(note, 108);
                let n = (fs * 0.35) as usize;
                let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
                synth.render(&mut l, &mut r);

                assert!(
                    l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0),
                    "{name} @ {fs}Hz produced non-finite or out-of-range sample"
                );
                let peak = l
                    .iter()
                    .chain(&r)
                    .map(|x| x.abs())
                    .fold(0.0_f32, f32::max);
                let rms = (l.iter().map(|&x| (x * x) as f64).sum::<f64>() / n as f64).sqrt();
                assert!(
                    peak > 0.02 && rms > 0.002,
                    "{name} @ {fs}Hz too quiet: peak={peak}, rms={rms}"
                );
            }
        }
    }

    #[test]
    fn controls_round_trip_and_cc_table_valid() {
        let mut synth = MalletSynth::new(MalletKind::Vibraphone, FS, 7);
        let table = synth.controls();
        assert_eq!(table.len(), 12);

        for (i, c) in table.iter().enumerate() {
            // No duplicate IDs or CCs, no reserved CCs
            assert!(table[..i].iter().all(|o| o.id != c.id), "duplicate id {}", c.id);
            if let Some(cc) = c.cc {
                assert!(
                    !(102..=112).contains(&cc) && ![6, 38, 98, 99, 100, 101].contains(&cc) && cc < 120,
                    "control {} uses reserved CC {cc}",
                    c.id
                );
                assert!(table[..i].iter().all(|o| o.cc != c.cc), "duplicate CC {cc}");
            }
            // Exact round-trip on default and arbitrary normalized values
            let v0 = synth.get_control(c.id).expect("readable control");
            assert!((0.0..=1.0).contains(&v0));
            assert!(synth.set_control(c.id, 0.37));
            assert!((synth.get_control(c.id).unwrap() - 0.37).abs() < 1e-12);
            assert!(synth.set_control(c.id, v0));
            assert!((synth.get_control(c.id).unwrap() - v0).abs() < 1e-12);
        }
        assert!(!synth.set_control("unknown_control", 0.5));
        assert!(synth.get_control("unknown_control").is_none());
    }

    #[test]
    fn zero_wear_is_bit_identical_and_nonzero_wear_differs() {
        for &(kind, note, name) in &ALL_KINDS {
            let render = |wear: Option<Wear>| {
                let mut synth = MalletSynth::new(kind, FS, 19);
                if let Some(w) = wear {
                    synth.set_wear(w);
                }
                synth.note_on(note, 100);
                let (mut l, mut r) = (vec![0.0_f32; 9_600], vec![0.0_f32; 9_600]);
                synth.render(&mut l, &mut r);
                (l, r)
            };

            let (mint_l, mint_r) = render(None);
            let (zero_l, zero_r) = render(Some(Wear::new(0.0, 99)));
            assert_eq!(mint_l, zero_l, "{name}: zero wear changed left channel");
            assert_eq!(mint_r, zero_r, "{name}: zero wear changed right channel");

            let (aged_l, _) = render(Some(Wear::new(0.75, 99)));
            let diff: f64 = mint_l
                .iter()
                .zip(&aged_l)
                .map(|(&a, &b)| ((a - b) as f64).abs())
                .sum::<f64>()
                / mint_l.len() as f64;
            assert!(diff > 1e-4, "{name}: nonzero wear had negligible effect ({diff})");
        }
    }

    #[test]
    fn vibraphone_sustain_pedal_holds_note() {
        let render_tail = |pedal_down: bool| {
            let mut vib = MalletSynth::new(MalletKind::Vibraphone, FS, 11);
            if pedal_down {
                vib.control_change(64, 127);
            }
            vib.note_on(64, 105);
            let (mut l, mut r) = (vec![0.0_f32; 4_800], vec![0.0_f32; 4_800]);
            vib.render(&mut l, &mut r);
            vib.note_off(64);
            let (mut tl, mut tr) = (vec![0.0_f32; 19_200], vec![0.0_f32; 19_200]);
            vib.render(&mut tl, &mut tr);
            // Measure RMS in the second half of the tail
            let tail = &tl[9_600..];
            (tail.iter().map(|&x| (x * x) as f64).sum::<f64>() / tail.len() as f64).sqrt()
        };

        let damped = render_tail(false);
        let sustained = render_tail(true);
        assert!(
            sustained > damped * 1.8,
            "Vibraphone sustain pedal should ring significantly longer: sustained={sustained}, damped={damped}"
        );
    }

    #[test]
    fn steelpan_and_tubular_bells_velocity_and_cc_response() {
        // Verify Steelpan CC74 (dark vs edge) and TubularBells Hertzian velocity brightness
        let render_rms = |kind: MalletKind, note: u8, vel: u8, cc: Option<(u8, u8)>| {
            let mut s = MalletSynth::new(kind, FS, 31);
            if let Some((c, v)) = cc {
                s.control_change(c, v);
            }
            s.note_on(note, vel);
            let n = (FS * 0.25) as usize;
            let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
            s.render(&mut l, &mut r);
            // High-frequency proxy: mean |dx| (first-difference RMS)
            let hf = (l.windows(2).map(|w| ((w[1] - w[0]) as f64).powi(2)).sum::<f64>()
                / (n - 1) as f64)
                .sqrt();
            let rms = (l.iter().map(|&x| (x * x) as f64).sum::<f64>() / n as f64).sqrt();
            (rms, hf / rms.max(1e-9))
        };

        let (_, sp_dark) = render_rms(MalletKind::Steelpan, 72, 95, Some((74, 10)));
        let (_, sp_edge) = render_rms(MalletKind::Steelpan, 72, 95, Some((74, 120)));
        assert!(
            sp_edge > sp_dark * 1.15,
            "Steelpan CC74 edge strike should be brighter than dark: edge={sp_edge}, dark={sp_dark}"
        );

        let (tb_pp_rms, tb_pp_hf) = render_rms(MalletKind::TubularBells, 64, 35, None);
        let (tb_ff_rms, tb_ff_hf) = render_rms(MalletKind::TubularBells, 64, 122, None);
        assert!(
            tb_ff_rms > tb_pp_rms * 2.0 && tb_ff_hf > tb_pp_hf * 1.05,
            "TubularBells Hertzian contact should grow louder and brighter with velocity: pp=({tb_pp_rms},{tb_pp_hf}), ff=({tb_ff_rms},{tb_ff_hf})"
        );
    }

    #[test]
    fn mpe_per_note_methods_clean_and_finite() {
        for kind in [
            MalletKind::Marimba,
            MalletKind::Vibraphone,
            MalletKind::Celesta,
            MalletKind::Steelpan,
            MalletKind::TubularBells,
            MalletKind::Bongos,
            MalletKind::Congas,
        ] {
            let mut s = MalletSynth::new(kind, FS, 19);
            s.note_on(64, 100);
            s.note_bend(64, 1.5);
            s.note_timbre(64, 0.85);
            s.poly_pressure(64, 0.7);
            let (mut l, mut r) = (vec![0.0_f32; 4800], vec![0.0_f32; 4800]);
            s.render(&mut l, &mut r);
            s.note_off_velocity(64, 115);
            let (mut tl, mut tr) = (vec![0.0_f32; 4800], vec![0.0_f32; 4800]);
            s.render(&mut tl, &mut tr);
            assert!(
                l.iter().chain(&r).chain(&tl).chain(&tr).all(|x| x.is_finite()),
                "{kind:?}: produced non-finite samples under MPE modulation"
            );
        }
    }
}
