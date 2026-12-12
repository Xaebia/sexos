//! Project SYMP — **SYMP Poly-5** five-voice poly-mod analog synthesizer (`poly5_pro.rs`).
//!
//! This is a line-by-line Rust port of the Cmajor "Pro-54" example patch
//! (<https://github.com/cmajor-lang/cmajor/tree/main/examples/patches/Pro54>), which is itself a
//! port of the DSP of Native Instruments' Pro-53, open-sourced by Cmajor Software Ltd.
//!
//! Original work: (C)2024 Cmajor Software Ltd, licensed GPLv3 (or later).
//! This port: part of Moan / Project SYMP, GPL-3.0. See SYMP_THIRD_PARTY_NOTICES.md.
//!
//! What is kept from the original, so the factory bank sounds as designed:
//! - Two anti-aliased (polyBLEP-style) oscillators with hard sync (B -> A), B low-frequency mode
//!   and keyboard on/off.
//! - Poly-Mod (filter envelope and Osc B -> Osc A frequency, Osc A pulse width, filter).
//! - Three filter versions: the original Pro-53 cascaded SVF + saturator ("Old", default),
//!   a zero-delay 4-pole OTA/ladder ("New") and its antiderivative-antialiased variant ("New AA").
//! - The exponential-segment envelopes, wheel-mod LFO/noise mixer, unison with glide,
//!   per-voice "Analog" detune and filter spread, LFO envelope re-trigger (Repeat),
//!   and the 4-tap modulated stereo delay.
//! - The voice allocator (oldest released voice first, 5 voices by default).
//!
//! Differences: external audio input and the A-440 test tone are left out, MIDI-clock sync of the
//! LFO and delay is not wired (no host tempo here), pitch bend arrives in semitones from the host.
//!
//! Real-time: all buffers are allocated in `new()`; `process()` does not allocate.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::poly5_pro_presets::{POLY5_BANK, POLY5_BANK_COUNT};

const NUM_VOICES: usize = 32;
const DELAY_MASK: i32 = 0x1ffff;
const DELAY_LEN: usize = (DELAY_MASK + 1) as usize;
const ENV_A_OFFSET: f32 = -0.02;
const MASTER_VOLUME: f32 = 0.224;
const NOTE_OFF_MARKER: i32 = -300;
const KNOB_SMOOTHING_TIME: i32 = 20;
const CONTROL_PERIOD: f32 = 1.0;
/// Output trim (+3.5 dB makeup over baseline 0.42) so Poly-5 sits alongside Halcyon/HexaFM
/// while `soft_clip` keeps stacked chords strictly bounded <= 1.0.
const OUTPUT_TRIM: f32 = 0.63;

/// Zero-alloc 15-tap linear-phase polyphase halfband decimator (2x -> 1x).
/// Provides >55 dB stopband rejection across the aliased band with 5 multiplies/sample.
#[derive(Clone, Copy, Default)]
struct HalfbandDecimator2x {
    even: [f32; 4],
    odd: [f32; 8],
}

impl HalfbandDecimator2x {
    const C1: f32 = 0.3020516;
    const C3: f32 = -0.06576764;
    const C5: f32 = 0.014779549;
    const C7: f32 = -0.001063505;

    #[inline]
    fn reset(&mut self) {
        self.even = [0.0; 4];
        self.odd = [0.0; 8];
    }

    #[inline]
    fn process(&mut self, x0: f32, x1: f32) -> f32 {
        self.even[3] = self.even[2];
        self.even[2] = self.even[1];
        self.even[1] = self.even[0];
        self.even[0] = x0;

        self.odd[7] = self.odd[6];
        self.odd[6] = self.odd[5];
        self.odd[5] = self.odd[4];
        self.odd[4] = self.odd[3];
        self.odd[3] = self.odd[2];
        self.odd[2] = self.odd[1];
        self.odd[1] = self.odd[0];
        self.odd[0] = x1;

        0.5 * self.even[3]
            + Self::C1 * (self.odd[3] + self.odd[4])
            + Self::C3 * (self.odd[2] + self.odd[5])
            + Self::C5 * (self.odd[1] + self.odd[6])
            + Self::C7 * (self.odd[0] + self.odd[7])
    }
}

// ============================================================================
// Parameters (raw values use the original units: 0..100 knobs, 0/1 switches)
// ============================================================================

pub mod p {
    pub const POLYMOD_FILTER_ENV: u32 = 0;
    pub const POLYMOD_OSC_B: u32 = 1;
    pub const POLYMOD_FREQ_A: u32 = 2;
    pub const POLYMOD_PW_A: u32 = 3;
    pub const POLYMOD_FILT: u32 = 4;
    pub const OSC_A_FREQ: u32 = 5;
    pub const OSC_A_SAW: u32 = 6;
    pub const OSC_A_PULSE: u32 = 7;
    pub const OSC_A_PW: u32 = 8;
    pub const OSC_A_SYNC: u32 = 9;
    pub const OSC_B_FREQ: u32 = 10;
    pub const OSC_B_FINE: u32 = 11;
    pub const OSC_B_SAW: u32 = 12;
    pub const OSC_B_TRI: u32 = 13;
    pub const OSC_B_PULSE: u32 = 14;
    pub const OSC_B_PW: u32 = 15;
    pub const OSC_B_LOW_FREQ: u32 = 16;
    pub const OSC_B_KEYBOARD: u32 = 17;
    pub const MIX_OSC_A: u32 = 18;
    pub const MIX_OSC_B: u32 = 19;
    pub const MIX_NOISE: u32 = 20;
    pub const FILTER_CUTOFF: u32 = 21;
    pub const FILTER_RES: u32 = 22;
    pub const FILTER_ENV_AMT: u32 = 23;
    pub const FILTER_KEYBOARD: u32 = 24;
    pub const FILTER_ATTACK: u32 = 25;
    pub const FILTER_DECAY: u32 = 26;
    pub const FILTER_SUSTAIN: u32 = 27;
    pub const FILTER_RELEASE: u32 = 28;
    pub const FILTER_HPF: u32 = 29;
    pub const FILTER_INVERT_ENV: u32 = 30;
    pub const AMP_ATTACK: u32 = 31;
    pub const AMP_DECAY: u32 = 32;
    pub const AMP_SUSTAIN: u32 = 33;
    pub const AMP_RELEASE: u32 = 34;
    pub const LFO_FREQ: u32 = 35;
    pub const LFO_SAW: u32 = 36;
    pub const LFO_TRI: u32 = 37;
    pub const LFO_PULSE: u32 = 38;
    pub const WHEEL_LFO_NOISE: u32 = 39;
    pub const WHEEL_FREQ_A: u32 = 40;
    pub const WHEEL_FREQ_B: u32 = 41;
    pub const WHEEL_PW_A: u32 = 42;
    pub const WHEEL_PW_B: u32 = 43;
    pub const WHEEL_FILTER: u32 = 44;
    pub const GLIDE: u32 = 45;
    pub const UNISON: u32 = 46;
    pub const RELEASE: u32 = 47;
    pub const VELOCITY: u32 = 48;
    pub const REPEAT: u32 = 49;
    pub const DRONE: u32 = 50;
    pub const ANALOG: u32 = 51;
    pub const DELAY_ON: u32 = 52;
    pub const DELAY_TIME: u32 = 53;
    pub const DELAY_SPREAD: u32 = 54;
    pub const DELAY_DEPTH: u32 = 55;
    pub const DELAY_RATE: u32 = 56;
    pub const DELAY_FEEDBACK: u32 = 57;
    pub const DELAY_HI_CUT: u32 = 58;
    pub const DELAY_LO_CUT: u32 = 59;
    pub const DELAY_INV: u32 = 60;
    pub const DELAY_WET: u32 = 61;
    pub const DELAY_SYNC: u32 = 62;
    pub const ACTIVE_VOICES: u32 = 63;
    pub const FILTER_VERSION: u32 = 64;
    pub const MASTER_TUNE: u32 = 65;
    pub const VOLUME: u32 = 66;
    pub const MOD_WHEEL: u32 = 67;
}

pub const POLY5_PARAM_COUNT: usize = 68;

const fn knob(id: u32, name: &'static str, group: &'static str, def: f32, unit: &'static str) -> ParamSpec {
    ParamSpec::new(id, name, group, 0.0, 100.0, def, unit, false)
}
const fn sw(id: u32, name: &'static str, group: &'static str, def: f32) -> ParamSpec {
    ParamSpec::new(id, name, group, 0.0, 1.0, def, "", true)
}

pub const POLY5_PARAM_SPECS: [ParamSpec; POLY5_PARAM_COUNT] = [
    knob(0, "Poly-Mod Filter Env", "Poly-Mod", 37.7953, "%"),
    knob(1, "Poly-Mod Osc B", "Poly-Mod", 50.3937, "%"),
    sw(2, "Poly-Mod > Freq A", "Poly-Mod", 1.0),
    sw(3, "Poly-Mod > PW A", "Poly-Mod", 0.0),
    sw(4, "Poly-Mod > Filter", "Poly-Mod", 0.0),
    knob(5, "Osc A Frequency", "Osc A", 63.7795, "st"),
    sw(6, "Osc A Saw", "Osc A", 1.0),
    sw(7, "Osc A Pulse", "Osc A", 0.0),
    knob(8, "Osc A Pulse Width", "Osc A", 19.685, "%"),
    sw(9, "Osc A Sync", "Osc A", 1.0),
    knob(10, "Osc B Frequency", "Osc B", 25.1968, "st"),
    knob(11, "Osc B Fine", "Osc B", 0.0, "ct"),
    sw(12, "Osc B Saw", "Osc B", 0.0),
    sw(13, "Osc B Triangle", "Osc B", 1.0),
    sw(14, "Osc B Pulse", "Osc B", 0.0),
    knob(15, "Osc B Pulse Width", "Osc B", 11.0236, "%"),
    sw(16, "Osc B Low Freq", "Osc B", 0.0),
    sw(17, "Osc B Keyboard", "Osc B", 1.0),
    knob(18, "Mixer Osc A", "Mixer", 61.4173, "%"),
    knob(19, "Mixer Osc B", "Mixer", 100.0, "%"),
    knob(20, "Mixer Noise", "Mixer", 0.0, "%"),
    knob(21, "Cutoff", "Filter", 29.9213, "st"),
    knob(22, "Resonance", "Filter", 29.1339, "%"),
    knob(23, "Filter Env Amount", "Filter", 37.0079, "st"),
    knob(24, "Filter Keyboard", "Filter", 100.0, "%"),
    knob(25, "Filter Attack", "Filter Env", 0.0, "%"),
    knob(26, "Filter Decay", "Filter Env", 68.5039, "%"),
    knob(27, "Filter Sustain", "Filter Env", 0.0, "%"),
    knob(28, "Filter Release", "Filter Env", 65.3543, "%"),
    sw(29, "Filter HPF Mode", "Filter", 0.0),
    sw(30, "Filter Env Invert", "Filter", 0.0),
    knob(31, "Amp Attack", "Amp Env", 0.0, "%"),
    knob(32, "Amp Decay", "Amp Env", 61.4173, "%"),
    knob(33, "Amp Sustain", "Amp Env", 71.6535, "%"),
    knob(34, "Amp Release", "Amp Env", 37.7953, "%"),
    knob(35, "LFO Frequency", "LFO", 73.2283, "Hz"),
    sw(36, "LFO Saw", "LFO", 0.0),
    sw(37, "LFO Triangle", "LFO", 0.0),
    sw(38, "LFO Pulse", "LFO", 1.0),
    knob(39, "Wheel LFO/Noise", "Wheel-Mod", 0.0, "%"),
    sw(40, "Wheel > Freq A", "Wheel-Mod", 1.0),
    sw(41, "Wheel > Freq B", "Wheel-Mod", 0.0),
    sw(42, "Wheel > PW A", "Wheel-Mod", 0.0),
    sw(43, "Wheel > PW B", "Wheel-Mod", 0.0),
    sw(44, "Wheel > Filter", "Wheel-Mod", 0.0),
    knob(45, "Glide", "Voice", 0.0, "%"),
    sw(46, "Unison", "Voice", 0.0),
    sw(47, "Release On", "Voice", 1.0),
    sw(48, "Velocity On", "Voice", 1.0),
    sw(49, "LFO Env Repeat", "LFO", 0.0),
    sw(50, "Amp Hold (Drone)", "Voice", 0.0),
    knob(51, "Analog", "Voice", 33.0709, "%"),
    sw(52, "Delay On", "Delay", 1.0),
    knob(53, "Delay Time", "Delay", 68.5039, "ms"),
    knob(54, "Delay Spread", "Delay", 41.7323, "%"),
    knob(55, "Delay Depth", "Delay", 0.0, "ms"),
    knob(56, "Delay Rate", "Delay", 0.0, "Hz"),
    knob(57, "Delay Feedback", "Delay", 26.7717, "%"),
    knob(58, "Delay High Cut", "Delay", 30.7087, "st"),
    knob(59, "Delay Low Cut", "Delay", 70.0787, "st"),
    sw(60, "Delay Invert", "Delay", 0.0),
    knob(61, "Delay Wet", "Delay", 20.4724, "%"),
    sw(62, "Delay Sync", "Delay", 0.0),
    ParamSpec::new(63, "Voices", "Voice", 1.0, 32.0, 5.0, "", true),
    ParamSpec::new(64, "Filter Version", "Filter", 0.0, 2.0, 0.0, "", true),
    knob(65, "Master Tune", "Out", 50.0, "ct"),
    knob(66, "Volume", "Out", 100.0, "%"),
    knob(67, "Mod Wheel", "Wheel-Mod", 0.0, "%"),
];

/// One factory patch: program number (111..888), name, category and raw values in `p::*` order.
#[derive(Debug, Clone, Copy)]
pub struct Poly5Patch {
    pub number: u16,
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; POLY5_PARAM_COUNT],
}

/// Order in which parameters are applied when a whole patch is loaded. Switch state that other
/// handlers read (voices, keyboard, HPF, invert, release, unison) goes first, as on the panel.
const APPLY_ORDER: [u32; POLY5_PARAM_COUNT] = {
    let mut order = [0u32; POLY5_PARAM_COUNT];
    let first = [
        p::ACTIVE_VOICES, p::FILTER_VERSION, p::OSC_B_KEYBOARD, p::OSC_B_LOW_FREQ, p::FILTER_HPF,
        p::FILTER_INVERT_ENV, p::RELEASE, p::VELOCITY, p::REPEAT, p::UNISON, p::DELAY_SYNC,
        p::DELAY_INV, p::DELAY_ON,
    ];
    let mut n = 0;
    while n < first.len() {
        order[n] = first[n];
        n += 1;
    }
    let mut id = 0u32;
    while id < POLY5_PARAM_COUNT as u32 {
        let mut skip = false;
        let mut k = 0;
        while k < first.len() {
            if first[k] == id {
                skip = true;
            }
            k += 1;
        }
        if !skip {
            order[n] = id;
            n += 1;
        }
        id += 1;
    }
    order
};

// ============================================================================
// State
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Mono {
    control_count: f32,
    knob_smoothing_counter: i32,
    glide: f32,
    glide_final: f32,
    glide_out: f32,
    glide_inc: f32,

    lfo_phase: f32,
    lfo_freq: f32,
    lfo_saw_a: f32,
    lfo_triangle_a: f32,
    lfo_pulse_a: f32,
    lfo_pulse_sign: bool,
    lfo_sh_a: f32,
    lfo_sh: f32,
    lfo_const: f32,

    noise_mem: i64,
    noise_filter_freq: f32,
    noise_filter_lpf: f32,

    lfo_noise_mix: f32,
    modulation_wheel: f32,

    env_a_d_fac: f32,
    env_a_r_fac: f32,
    env_a_rel: f32,
    env_a_att: f32,
    env_a_sus: f32,

    env_f_d_fac: f32,
    env_f_r_fac: f32,
    env_f_rel: f32,
    env_f_att: f32,
    env_f_sus: f32,

    osc_b_pulse_a: f32,
    osc_b_saw_a: f32,
    osc_b_tri_a: bool,
    osc_b_fm_wm: f32,
    osc_b_pw: f32,
    osc_b_pw_inc: f32,
    osc_b_pw_wm: f32,
    osc_b_lof: f32,
    osc_b_keyboard: f32,
    osc_b_freq: f32,
    osc_b_pitch: f32,
    osc_b_fine: f32,

    polymod_osc_b: f32,
    polymod_env_f: f32,

    osc_a_saw_a: f32,
    osc_a_fm_wm: f32,
    osc_a_fm_pm: f32,
    osc_a_pw: f32,
    osc_a_pw_inc: f32,
    osc_a_pw_wm: f32,
    osc_a_pw_pm: f32,
    osc_a_pulse_active: bool,
    osc_a_saw_active: f32,
    osc_a_freq: f32,
    osc_sync_active: bool,

    mixer_osc_a: f32,
    mixer_osc_a_inc: f32,
    mixer_osc_b: f32,
    mixer_osc_b_inc: f32,
    mixer_noise: f32,

    filter_wm: f32,
    filter_pm: f32,
    filter_env: f32,
    filter_env_inc: f32,
    filter_hpf: bool,
    filter_d: f32,
    filter_fmax: f32,
    filter_keyboard: f32,
    filter_keyboard_inc: f32,
    filter_cutoff: f32,
    filter_event: f32,
    filter_event_inc: f32,
    filter_res: f32,
    filter_n_d: f32,
    filter_n_fmax: f32,
    filter1_hpf: f32,

    smoother_count: i32,
    volume_smooth: f32,
    volume_inc: f32,
    delay_active: bool,
    delay_dry_smooth: f32,
    delay_dry_inc: f32,
    delay_wet_smooth: f32,
    delay_wet_inc: f32,
    delay_feedback_smooth: f32,
    delay_feedback_inc: f32,
    delay_hpf_f: f32,
    delay_hpf_lpf: f32,
    delay_lpf_f: f32,
    delay_lpf_lpf: f32,
    delay_time_mod: [f32; 4],
    delay_time_inc: [f32; 4],
    delay_buffer_in: i32,

    filter_envelope_final: f32,
    filter_keyboard_final: f32,
    osc_a_pw_final: f32,
    osc_b_pw_final: f32,
    mixer_osc_a_final: f32,
    mixer_osc_b_final: f32,

    volume_final: f32,
    delay_wet_knob: f32,
    delay_wet_final: f32,
    delay_dry_final: f32,
    delay_feedback_knob: f32,
    delay_feedback_final: f32,
    delay_inv: f32,
    delay_sum: f32,
    delay_time: f32,
    delay_time_n: [f32; 4],
    delay_rate: f32,
    delay_rate_n: [f32; 4],
    delay_depth_knob: f32,
    delay_depth: f32,
    delay_lfo_pos: [f32; 4],
    delay_spread: f32,
    delay_sync: bool,

    pitch_bend: f32,
    master_tune: f32,
    tune: f32,
    velocity_amp: f32,
    velocity_filter: f32,
    filter_envelope_inv: f32,
    envelope_release: f32,
    unison_active: bool,
    unison_note: f32,
    repeat_active: bool,
    drone_active: bool,
    unison_gate: f32,

    filter_k: f32,
}

#[derive(Clone, Copy, Default)]
struct Voice {
    is_active: bool,
    gate: f32,
    note_number: f32,
    pitch: f32,
    unison_rnd: f32,
    osc_a_rnd: f32,
    osc_a_tune: f32,
    osc_b_rnd: f32,
    osc_b_tune: f32,

    env_a_out: f32,
    env_a_level: f32,
    env_a_peak: f32,
    env_a_inc: f32,
    env_a_sdif: f32,
    env_a_fac: f32,
    env_a_stage: i32,

    env_f_out: f32,
    env_f_level: f32,
    env_f_peak: f32,
    env_f_inc: f32,
    env_f_sdif: f32,
    env_f_fac: f32,
    env_f_stage: i32,

    osc_b_f: f32,
    osc_b_phase: f32,
    osc_b_saw_aa2: f32,
    osc_b_pulse_aa2: f32,

    polymod_env_rnd: f32,

    osc_a_f: f32,
    osc_a_phase: f32,
    osc_a_saw_aa2: f32,
    osc_a_pulse_aa2: f32,
    eq_last: f32,
    filter_event: f32,
    filter_bpf: f32,
    filter_lpf: f32,
    filter_f_inc: f32,
    filter_f_smooth: f32,
    filter_rnd: f32,
    filter_n_bpf: f32,
    filter_n_lpf: f32,
    saturator_out: f32,
    filter1_hp_lpf: f32,

    filter_s: [f32; 4],
    filter_x: f32,
    filter_xn: [f32; 4],
    filter_f0: [f32; 4],

    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
}

/// SYMP Poly-5 engine (`org.symp.poly5`).
pub struct SympPoly5ProEngine {
    host_sr: f32,
    sr: f32,
    tau: f32,
    tau_filter: f32,
    pi_over_sr: f32,
    decim_l: HalfbandDecimator2x,
    decim_r: HalfbandDecimator2x,

    st: Mono,
    voices: [Voice; NUM_VOICES],
    delay_buffer: Vec<f32>,
    sustain_active: bool,
    filter_version: i32,
    youngest_off_voice: i32,
    oldest_voice: i32,
    active_voices: i32,

    coll_next: [i32; NUM_VOICES],
    coll_prev: [i32; NUM_VOICES],
    coll_note: [i32; NUM_VOICES],
    coll_sustain: [bool; NUM_VOICES],
    coll_hold: [bool; NUM_VOICES],

    exp_lut: Box<[f32; 2401]>,
    exp_slope: Box<[f32; 2400]>,

    params: [f32; POLY5_PARAM_COUNT],
    current_preset: usize,
    tuning: TuningTable,
}

#[inline]
fn wrapv(i: i32) -> usize {
    i.rem_euclid(NUM_VOICES as i32) as usize
}

#[inline]
fn undenormalise(f: f32) -> f32 {
    if -1e-12 < f && f < 1e-12 {
        0.0
    } else {
        f
    }
}

#[inline]
fn sign(v: f32) -> f32 {
    if v >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn get_phase(ph2: f32) -> f32 {
    if ph2 >= 1.0 {
        ph2 - 2.0
    } else if ph2 <= -1.0 {
        ph2 + 2.0
    } else {
        ph2
    }
}

/// 0..1.50845 range only.
#[inline]
fn fasttanf(x: f32) -> f32 {
    let a = ((-0.0896638 * x + 0.0388452) * x + 1.00005) * x;
    let b = (-0.430871 * x + 0.0404318) * x + 1.0;
    a / b
}

#[inline]
fn fasttanhf(x: f32) -> f32 {
    if x.abs() > 4.9717869 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let x2 = x * x;
    let a = (((x2 + 378.0) * x2 + 17325.0) * x2 + 135135.0) * x;
    let b = ((28.0 * x2 + 3150.0) * x2 + 62370.0) * x2 + 135135.0;
    a / b
}

#[inline]
fn logcosh(x: f32) -> f32 {
    if x.abs() < 12.0 {
        ((x as f64).cosh_ext()).ln() as f32
    } else {
        x.abs() - core::f32::consts::LN_2
    }
}

trait CoshExt {
    fn cosh_ext(self) -> f64;
}
impl CoshExt for f64 {
    #[inline]
    fn cosh_ext(self) -> f64 {
        let e = self.exp();
        0.5 * (e + 1.0 / e)
    }
}

#[inline]
fn tanhaa(x: f32, x_out: &mut f32, out_f0: &mut f32) -> f32 {
    let x2 = *x_out;
    *x_out = x;
    let dx = x - x2;
    if dx.abs() < 0.001 {
        *out_f0 = -2.0;
        ((x + x2) * 0.5).tanh()
    } else {
        if *out_f0 < -1.0 {
            *out_f0 = logcosh(x2);
        }
        let f0 = logcosh(x);
        let y = (f0 - *out_f0) / dx;
        *out_f0 = f0;
        y
    }
}

impl SympPoly5ProEngine {
    pub fn new(sample_rate: f32) -> Self {
        let mut exp_lut = Box::new([0.0_f32; 2401]);
        let mut exp_slope = Box::new([0.0_f32; 2400]);
        exp_lut[0] = 2.0_f64.powf(-20.0) as f32;
        for i in 1..2401 {
            let value = 2.0_f32.powf((i as f32 - 1200.0) / 60.0);
            exp_lut[i] = value;
            exp_slope[i - 1] = value - exp_lut[i - 1];
        }
        let host_sr = sample_rate.max(8000.0);
        let sr = host_sr * 2.0;
        let mut e = Self {
            host_sr,
            sr,
            tau: 1.0 / sr,
            tau_filter: 6.283 / sr,
            pi_over_sr: core::f32::consts::PI / sr,
            decim_l: HalfbandDecimator2x::default(),
            decim_r: HalfbandDecimator2x::default(),
            st: Mono::default(),
            voices: [Voice::default(); NUM_VOICES],
            delay_buffer: vec![0.0; DELAY_LEN],
            sustain_active: false,
            filter_version: 0,
            youngest_off_voice: -1,
            oldest_voice: -1,
            active_voices: 5,
            coll_next: [0; NUM_VOICES],
            coll_prev: [0; NUM_VOICES],
            coll_note: [NOTE_OFF_MARKER; NUM_VOICES],
            coll_sustain: [false; NUM_VOICES],
            coll_hold: [false; NUM_VOICES],
            exp_lut,
            exp_slope,
            params: [0.0; POLY5_PARAM_COUNT],
            current_preset: 0,
            tuning: TuningTable::default(),
        };
        e.init();
        e.load_patch(&POLY5_BANK[0].values);
        e
    }

    fn init(&mut self) {
        self.st = Mono::default();
        self.voices = [Voice::default(); NUM_VOICES];
        self.decim_l.reset();
        self.decim_r.reset();
        self.update_all_tau_dependent();
        self.st.filter_envelope_inv = 1.0;
        self.st.glide_out = 36.0;
        self.st.control_count = 100.0;
        self.st.noise_mem = 1;
        self.st.delay_inv = 1.0;
        self.coll_sustain = [false; NUM_VOICES];
        self.coll_hold = [false; NUM_VOICES];
        self.coll_note = [NOTE_OFF_MARKER; NUM_VOICES];
        self.all_sound_off();
    }

    // ---- exponential helpers -------------------------------------------------------------

    #[inline]
    fn fast_exp(&self, v: f32) -> f32 {
        let trunc = v as i32;
        if trunc > 2399 {
            return self.exp_lut[2400];
        }
        if trunc < 0 {
            return 0.0;
        }
        let t = trunc as usize;
        self.exp_lut[t] + (v - trunc as f32) * self.exp_slope[t]
    }
    #[inline]
    fn pitch_to_freq(&self, v: f32) -> f32 {
        self.fast_exp(v * 5.0 + 1381.881_6)
    }
    #[inline]
    fn time_to_increment(&self, v: f32) -> f32 {
        self.fast_exp(1797.947 - v * 9.965_784)
    }
    #[inline]
    fn exp_db(&self, v: f32) -> f32 {
        self.fast_exp(v * 9.965_784 + 1200.0)
    }
    #[inline]
    fn exp_e(&self, v: f32) -> f32 {
        self.fast_exp(v * 86.561_7 + 1200.0)
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
        self.retune_all_a();
        self.retune_all_b();
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    #[inline]
    fn tuned_pitch_to_freq(&self, note_pitch: f32, offset_semi: f32) -> f32 {
        let base_hz = self.tuning.note_to_hz_f32(note_pitch);
        if offset_semi.abs() > 1e-6 {
            base_hz * 2.0_f32.powf(offset_semi / 12.0)
        } else {
            base_hz
        }
    }

    #[inline]
    fn retune_voice(&mut self, v: usize) {
        let vo = &self.voices[v];
        let fa = self.tuned_pitch_to_freq(vo.pitch, vo.osc_a_tune + vo.mpe_pitch_offset);
        let fb = if self.st.osc_b_keyboard > 0.5 {
            self.tuned_pitch_to_freq(vo.pitch, vo.osc_b_tune + vo.mpe_pitch_offset)
        } else {
            self.pitch_to_freq(vo.osc_b_tune)
        };
        self.voices[v].osc_a_f = fa;
        self.voices[v].osc_b_f = fb;
    }

    fn retune_all_a(&mut self) {
        for v in 0..NUM_VOICES {
            self.voices[v].osc_a_tune = self.st.osc_a_freq + self.voices[v].osc_a_rnd + self.st.tune;
            let f = self.tuned_pitch_to_freq(
                self.voices[v].pitch,
                self.voices[v].osc_a_tune + self.voices[v].mpe_pitch_offset,
            );
            self.voices[v].osc_a_f = f;
        }
    }

    fn retune_all_b(&mut self) {
        for v in 0..NUM_VOICES {
            self.voices[v].osc_b_tune = self.st.osc_b_lof
                + self.st.osc_b_pitch
                + self.st.osc_b_fine
                + self.voices[v].osc_b_rnd
                + self.st.tune;
            let f = if self.st.osc_b_keyboard > 0.5 {
                self.tuned_pitch_to_freq(
                    self.voices[v].pitch,
                    self.voices[v].osc_b_tune + self.voices[v].mpe_pitch_offset,
                )
            } else {
                self.pitch_to_freq(self.voices[v].osc_b_tune)
            };
            self.voices[v].osc_b_f = f;
        }
    }

    fn compute_res(&mut self) {
        let r = self.st.filter_res;
        let mut res = if r < 0.25 {
            2.32 * r
        } else if r < 0.5 {
            0.52 * r + 0.45
        } else if r < 0.75 {
            0.92 * r + 0.25
        } else {
            0.036 * r + 0.913
        };
        self.st.filter_d = 2.0 - 2.0 * res;
        self.st.filter_fmax = if self.st.filter_hpf {
            0.5 + 0.0318 * res * (27.5989 + res)
        } else {
            0.7352 + 0.2930 * res * (1.3075 + res)
        };
        res *= 0.8;
        self.st.filter_n_d = 2.0 - 2.0 * res;
        self.st.filter_n_fmax = if self.st.filter_hpf {
            0.5 + 0.0318 * res * (27.5989 + res)
        } else {
            0.7352 + 0.2930 * res * (1.3075 + res)
        };
    }

    fn release_factor(&self, rel: f32) -> f32 {
        let factor = self.time_to_increment(self.st.envelope_release * rel) * self.tau;
        if factor > 1.0 {
            0.0
        } else {
            1.0 - factor
        }
    }

    fn update_lfo_shape(&mut self, which: u8, on: bool) {
        // which: 0 saw, 1 tri, 2 pulse — mirrors the panel's three-button S&H logic.
        let st = &mut self.st;
        let (saw, tri, pulse) = (st.lfo_saw_a, st.lfo_triangle_a, st.lfo_pulse_a);
        let (a, b) = match which {
            0 => (pulse, tri),
            1 => (pulse, saw),
            _ => (tri, saw),
        };
        if on {
            st.lfo_const = 0.0;
            if st.lfo_sh_a == 0.0 {
                match which {
                    0 => st.lfo_saw_a = 0.4,
                    1 => st.lfo_triangle_a = 0.4,
                    _ => st.lfo_pulse_a = 0.4,
                }
                if a != 0.0 && b != 0.0 {
                    st.lfo_sh_a = 1.0;
                    st.lfo_triangle_a = 0.0;
                    st.lfo_pulse_a = 0.0;
                    st.lfo_saw_a = 0.0;
                }
            }
        } else {
            match which {
                0 => st.lfo_saw_a = 0.0,
                1 => st.lfo_triangle_a = 0.0,
                _ => st.lfo_pulse_a = 0.0,
            }
            if st.lfo_sh_a != 0.0 {
                st.lfo_sh_a = 0.0;
                match which {
                    0 => {
                        st.lfo_pulse_a = 0.4;
                        st.lfo_triangle_a = 0.4;
                    }
                    1 => {
                        st.lfo_pulse_a = 0.4;
                        st.lfo_saw_a = 0.4;
                    }
                    _ => {
                        st.lfo_triangle_a = 0.4;
                        st.lfo_saw_a = 0.4;
                    }
                }
            } else if a == 0.0 && b == 0.0 {
                st.lfo_const = 0.4;
            }
        }
        if which == 2 {
            st.lfo_pulse_a = if on { 0.4 } else { 0.0 };
        }
    }

    // ---- parameter handlers (the original `event` functions) ------------------------------

    fn apply_param(&mut self, id: u32, raw: f32) {
        let value = raw * 0.01;
        match id {
            p::POLYMOD_FILTER_ENV => {
                let k = 0.4 + 4.7 * value;
                self.st.polymod_env_f = k * k - 0.16;
            }
            p::POLYMOD_OSC_B => self.st.polymod_osc_b = 3.09 * value,
            p::POLYMOD_FREQ_A => self.st.osc_a_fm_pm = if raw != 0.0 { 0.4 } else { 0.0 },
            p::POLYMOD_PW_A => self.st.osc_a_pw_pm = if raw != 0.0 { -1.0 } else { 0.0 },
            p::POLYMOD_FILT => self.st.filter_pm = if raw != 0.0 { 3.8 } else { 0.0 },
            p::OSC_A_FREQ => {
                self.st.osc_a_freq = (-24 + ((0.375 * 127.0) * value + 0.4) as i32) as f32 + 12.0;
                self.retune_all_a();
            }
            p::OSC_A_SAW => {
                self.st.osc_a_saw_active = if raw != 0.0 { 1.0 } else { 0.0 };
                self.st.osc_a_saw_a = self.st.mixer_osc_a * self.st.osc_a_saw_active;
            }
            p::OSC_A_PULSE => self.st.osc_a_pulse_active = raw != 0.0,
            p::OSC_A_PW => {
                self.st.osc_a_pw_final = value * 2.0 - 1.0;
                self.smooth_value();
            }
            p::OSC_A_SYNC => self.st.osc_sync_active = raw > 0.0,
            p::OSC_B_FREQ => {
                self.st.osc_b_freq = 0.375 * 127.0 * value;
                self.update_osc_b_pitch();
                self.retune_all_b();
            }
            p::OSC_B_FINE => {
                self.st.osc_b_fine = 0.015 + 0.935 * value;
                self.retune_all_b();
            }
            p::OSC_B_SAW => self.st.osc_b_saw_a = if raw != 0.0 { 0.5 } else { 0.0 },
            p::OSC_B_TRI => self.st.osc_b_tri_a = raw != 0.0,
            p::OSC_B_PULSE => self.st.osc_b_pulse_a = if raw != 0.0 { 1.0 } else { 0.0 },
            p::OSC_B_PW => {
                self.st.osc_b_pw_final = value * 2.0 - 1.0;
                self.smooth_value();
            }
            p::OSC_B_LOW_FREQ => {
                self.st.osc_b_lof = if raw != 0.0 { -91.3 } else { 0.0 };
                self.retune_all_b();
            }
            p::OSC_B_KEYBOARD => {
                self.st.osc_b_keyboard = if raw != 0.0 { 1.0 } else { 0.0 };
                self.update_osc_b_pitch();
                self.retune_all_b();
            }
            p::MIX_OSC_A => {
                self.st.mixer_osc_a_final = value;
                self.smooth_value();
            }
            p::MIX_OSC_B => {
                self.st.mixer_osc_b_final = 2.0 * value;
                self.smooth_value();
            }
            p::MIX_NOISE => self.st.mixer_noise = 0.35 * 5.0 * value,
            p::FILTER_CUTOFF => {
                self.st.filter_cutoff = -39.0 + (120.0 * value) as i32 as f32;
                self.smooth_value();
            }
            p::FILTER_RES => {
                self.st.filter_res = value;
                self.st.filter_k = 4.1 * value;
                self.compute_res();
                self.smooth_value();
            }
            p::FILTER_HPF => {
                self.st.filter_hpf = raw > 0.0;
                self.compute_res();
                self.smooth_value();
            }
            p::FILTER_ENV_AMT => {
                self.st.filter_envelope_final = self.st.filter_envelope_inv * 192.0 * value;
                self.smooth_value();
            }
            p::FILTER_INVERT_ENV => {
                self.st.filter_envelope_inv = if raw != 0.0 { -1.0 } else { 1.0 };
                if self.st.filter_envelope_final > 0.0 {
                    self.st.filter_envelope_final *= self.st.filter_envelope_inv;
                } else {
                    self.st.filter_envelope_final = -self.st.filter_envelope_final * self.st.filter_envelope_inv;
                }
                self.smooth_value();
            }
            p::FILTER_KEYBOARD => {
                self.st.filter_keyboard_final = value;
                self.smooth_value();
            }
            p::FILTER_ATTACK => {
                self.st.env_f_att = self.tau * self.time_to_increment(-5.0 + 90.7 * value);
            }
            p::FILTER_DECAY => {
                let factor = self.time_to_increment(-3.0 + 85.0 * value) * self.tau;
                self.st.env_f_d_fac = if factor > 1.0 { 0.0 } else { 1.0 - factor };
                for v in &mut self.voices {
                    if v.env_f_stage == 1 {
                        v.env_f_fac = self.st.env_f_d_fac;
                    }
                }
            }
            p::FILTER_SUSTAIN => {
                self.st.env_f_sus = 0.98 * value;
                for v in &mut self.voices {
                    if v.env_f_stage == 1 {
                        v.env_f_level = self.st.env_f_sus * v.env_f_peak;
                        v.env_f_sdif = v.env_f_out - v.env_f_level;
                    }
                }
            }
            p::FILTER_RELEASE => {
                self.st.env_f_rel = -10.0 + 92.7 * value;
                self.st.env_f_r_fac = self.release_factor(self.st.env_f_rel);
                for v in &mut self.voices {
                    if v.env_f_stage == 2 {
                        v.env_f_fac = self.st.env_f_r_fac;
                    }
                }
            }
            p::AMP_ATTACK => {
                self.st.env_a_att = self.tau * self.time_to_increment(-5.0 + 90.7 * value);
            }
            p::AMP_DECAY => {
                let factor = self.time_to_increment(-3.0 + 85.0 * value) * self.tau;
                self.st.env_a_d_fac = if factor > 1.0 { 0.0 } else { 1.0 - factor };
                for v in &mut self.voices {
                    if v.env_a_stage == 1 {
                        v.env_a_fac = self.st.env_a_d_fac;
                    }
                }
            }
            p::AMP_SUSTAIN => {
                self.st.env_a_sus = 0.95 * value;
                for v in &mut self.voices {
                    if v.env_a_stage == 1 {
                        v.env_a_level = (v.env_a_peak - ENV_A_OFFSET) * self.st.env_a_sus + ENV_A_OFFSET;
                        v.env_a_sdif = v.env_a_out - v.env_a_level;
                    }
                }
            }
            p::AMP_RELEASE => {
                self.st.env_a_rel = -10.0 + 92.0 * value;
                self.st.env_a_r_fac = self.release_factor(self.st.env_a_rel);
                for v in &mut self.voices {
                    if v.env_a_stage == 2 {
                        v.env_a_fac = self.st.env_a_r_fac;
                    }
                }
            }
            p::LFO_FREQ => {
                let pitch = -92.7 + 116.7 * value;
                self.st.lfo_freq = self.pitch_to_freq(pitch);
            }
            p::LFO_SAW => self.update_lfo_shape(0, raw != 0.0),
            p::LFO_TRI => self.update_lfo_shape(1, raw != 0.0),
            p::LFO_PULSE => self.update_lfo_shape(2, raw != 0.0),
            p::WHEEL_LFO_NOISE => self.st.lfo_noise_mix = value,
            p::WHEEL_FREQ_A => self.st.osc_a_fm_wm = if raw != 0.0 { 0.4 } else { 0.0 },
            p::WHEEL_FREQ_B => self.st.osc_b_fm_wm = if raw != 0.0 { 0.4 } else { 0.0 },
            p::WHEEL_PW_A => self.st.osc_a_pw_wm = if raw != 0.0 { 1.0 } else { 0.0 },
            p::WHEEL_PW_B => self.st.osc_b_pw_wm = if raw != 0.0 { 1.0 } else { 0.0 },
            p::WHEEL_FILTER => self.st.filter_wm = if raw != 0.0 { 60.0 } else { 0.0 },
            p::GLIDE => {
                self.st.glide = self.exp_db(80.0 - 72.0 * value);
                if self.st.unison_active {
                    self.set_glide_inc();
                }
            }
            p::UNISON => self.set_unison(raw != 0.0),
            p::RELEASE => {
                self.st.envelope_release = if raw != 0.0 { 1.0 } else { 0.0 };
                self.st.env_a_r_fac = self.release_factor(self.st.env_a_rel);
                self.st.env_f_r_fac = self.release_factor(self.st.env_f_rel);
                for v in &mut self.voices {
                    if v.env_a_stage == 2 {
                        v.env_a_fac = self.st.env_a_r_fac;
                    }
                    if v.env_f_stage == 2 {
                        v.env_f_fac = self.st.env_f_r_fac;
                    }
                }
            }
            p::VELOCITY => {
                if raw != 0.0 {
                    self.st.velocity_filter = 0.55;
                    self.st.velocity_amp = 0.8;
                } else {
                    self.st.velocity_filter = 0.0;
                    self.st.velocity_amp = 0.0;
                }
            }
            p::REPEAT => self.st.repeat_active = raw != 0.0,
            p::DRONE => self.set_drone(raw != 0.0),
            p::ANALOG => self.set_analog(value),
            p::DELAY_ON => {
                if raw < 0.5 {
                    self.st.delay_active = false;
                    self.st.delay_wet_final = 0.0;
                    self.st.delay_dry_final = 1.0;
                    self.smoother();
                } else if !self.st.delay_active {
                    self.st.delay_active = true;
                    self.update_delay_wet_dry();
                    self.smoother();
                    self.st.delay_sum = 0.0;
                    self.st.delay_hpf_lpf = 0.0;
                    self.st.delay_lpf_lpf = 0.0;
                    self.st.delay_time_inc = [0.0; 4];
                    self.st.delay_lfo_pos = [0.0; 4];
                    self.st.delay_time_mod = self.st.delay_time_n;
                    self.delay_buffer.fill(0.0);
                }
            }
            p::DELAY_TIME => {
                self.st.delay_time = self.exp_db(-60.0 + 60.0 * value);
                self.compute_delay_times();
            }
            p::DELAY_SPREAD => {
                self.st.delay_spread = value;
                self.compute_delay_times();
            }
            p::DELAY_DEPTH => {
                self.st.delay_depth_knob = if value > 0.0 { self.exp_e(5.0 * value) * 0.000185 } else { 0.0 };
                self.st.delay_depth = self.st.delay_depth_knob * self.sr;
                self.compute_delay_times();
            }
            p::DELAY_RATE => {
                self.st.delay_rate = self.pitch_to_freq(-60.0 + 80.0 * value);
                self.update_delay_rates();
            }
            p::DELAY_FEEDBACK => {
                self.st.delay_feedback_knob = value * 0.25;
                self.update_delay_feedback();
                self.smoother();
            }
            p::DELAY_LO_CUT => {
                self.st.delay_lpf_f = (self.pitch_to_freq(40.0 + 80.0 * value) * self.tau_filter).min(0.99);
            }
            p::DELAY_HI_CUT => {
                self.st.delay_hpf_f = (self.pitch_to_freq(120.0 * value) * self.tau_filter).min(0.99);
                self.update_delay_feedback();
                self.smoother();
            }
            p::DELAY_INV => {
                self.st.delay_inv = if raw >= 0.5 { -1.0 } else { 1.0 };
                self.update_delay_feedback();
                self.st.delay_wet_final =
                    self.st.delay_wet_knob * (1.828 - 0.828 * self.st.delay_wet_knob) * 0.5 * self.st.delay_inv;
                self.smoother();
            }
            p::DELAY_WET => {
                self.st.delay_wet_knob = value;
                if self.st.delay_active {
                    self.update_delay_wet_dry();
                    self.smoother();
                }
            }
            p::DELAY_SYNC => {
                self.st.delay_sync = raw >= 0.5;
                if !self.st.delay_sync {
                    let p0 = self.st.delay_lfo_pos[0];
                    self.st.delay_lfo_pos = [p0; 4];
                }
                self.update_delay_rates();
                self.compute_delay_times();
            }
            p::ACTIVE_VOICES => {
                let v = (raw.round() as i32).clamp(1, NUM_VOICES as i32);
                if self.active_voices != v {
                    self.active_voices = v;
                    self.all_sound_off();
                }
            }
            p::FILTER_VERSION => {
                let n = raw * 0.5;
                self.filter_version = if n > 0.6 { 2 } else if n < 0.3 { 0 } else { 1 };
            }
            p::MASTER_TUNE => {
                self.st.master_tune = -0.7 + 1.4 * value;
                self.st.tune = self.st.master_tune + self.st.pitch_bend;
                self.retune_all_a();
                self.retune_all_b();
            }
            p::VOLUME => {
                self.st.volume_final = MASTER_VOLUME * value;
                self.smoother();
            }
            p::MOD_WHEEL => self.st.modulation_wheel = value * 5.0,
            _ => {}
        }
    }

    fn update_osc_b_pitch(&mut self) {
        let kb = self.st.osc_b_keyboard;
        self.st.osc_b_pitch =
            12.0 + 11.0 - 35.0 * kb + ((2.0 - kb) * (self.st.osc_b_freq + 0.4)) as i32 as f32;
    }

    fn update_delay_wet_dry(&mut self) {
        let w = self.st.delay_wet_knob;
        self.st.delay_wet_final = w * (1.828 - 0.828 * w) * 0.5 * self.st.delay_inv;
        self.st.delay_dry_final = (1.0 - w) * (1.828 - 0.828 * (1.0 - w));
    }

    fn update_delay_feedback(&mut self) {
        self.st.delay_feedback_final =
            self.st.delay_feedback_knob * self.st.delay_inv * (1.0 - 0.5 * self.st.delay_hpf_f);
    }

    fn update_delay_rates(&mut self) {
        let r = self.st.delay_rate;
        if self.st.delay_sync {
            self.st.delay_rate_n[0] = r;
        } else {
            self.st.delay_rate_n = [r * 1.029, r * 0.917, r * 0.972, r * 1.091];
        }
    }

    fn set_glide_inc(&mut self) {
        if self.st.glide_final == self.st.glide_out {
            self.st.glide_inc = 0.0;
        } else if self.st.glide_final > self.st.glide_out {
            self.st.glide_inc = self.st.glide * self.tau * CONTROL_PERIOD;
        } else {
            self.st.glide_inc = -self.st.glide * self.tau * CONTROL_PERIOD;
        }
    }

    /// Point all unison voices at `glide_final`, either at once or by starting the glide.
    fn unison_retarget(&mut self) {
        if self.st.glide_final == self.st.glide_out {
            self.st.glide_inc = 0.0;
            for v in 0..self.active_voices as usize {
                self.voices[v].pitch = self.st.glide_final + self.voices[v].unison_rnd;
                self.retune_voice(v);
            }
        } else {
            self.set_glide_inc();
        }
    }

    fn release_envelopes(&mut self, v: usize) {
        let st = self.st;
        let vo = &mut self.voices[v];
        vo.env_a_stage = 2;
        vo.env_a_fac = st.env_a_r_fac;
        vo.env_a_level = ENV_A_OFFSET;
        vo.env_a_sdif = vo.env_a_out - vo.env_a_level;
        vo.env_f_stage = 2;
        vo.env_f_fac = st.env_f_r_fac;
        vo.env_f_level = 0.0;
        vo.env_f_sdif = vo.env_f_out - vo.env_f_level;
    }

    /// Gate-on of both envelopes for one voice (`vel` 0..128).
    fn gate_on_envelopes(&mut self, v: usize, vel: f32) {
        let st = self.st;
        let peak_a = 0.5 + st.velocity_amp * (vel * 0.0078125 - 0.5);
        let peak_f = 0.5 + st.velocity_filter * (vel * 0.0078125 - 0.5);
        let vo = &mut self.voices[v];
        vo.is_active = true;
        // Subtle deterministic analog CV-feedthrough impulse when filter is in self-oscillation
        // so resonant percussion/bell patches (Sine Kik, Bassdrum Five, Glassbell, etc.) speak
        // immediately on gate-on instead of taking >1 s to grow from 1e-7 noise floor.
        if st.filter_res > 0.92 {
            let kick = 1.5e-2 * ((st.filter_res - 0.92) / 0.08).clamp(0.0, 1.0);
            vo.filter_bpf += kick;
            vo.filter_s[0] += kick * 0.5;
        }
        if vo.env_a_out > peak_a {
            vo.env_a_peak = vo.env_a_out;
            vo.env_a_stage = 1;
            vo.env_a_fac = st.env_a_d_fac;
            vo.env_a_level = (vo.env_a_peak - ENV_A_OFFSET) * st.env_a_sus + ENV_A_OFFSET;
            vo.env_a_sdif = vo.env_a_peak - vo.env_a_level;
        } else {
            vo.env_a_inc = peak_a * st.env_a_att;
            vo.env_a_peak = peak_a;
            vo.env_a_stage = 0;
        }
        if vo.env_f_out > peak_f {
            vo.env_f_peak = vo.env_f_out;
            vo.env_f_stage = 1;
            vo.env_f_fac = st.env_f_d_fac;
            vo.env_f_level = vo.env_f_peak * st.env_f_sus;
            vo.env_f_sdif = vo.env_f_out - vo.env_f_level;
        } else {
            vo.env_f_inc = peak_f * st.env_f_att;
            vo.env_f_peak = peak_f;
            vo.env_f_stage = 0;
            vo.env_f_sdif = 1.0;
        }
    }

    fn set_unison(&mut self, on: bool) {
        self.st.unison_active = on;
        if !on {
            self.st.glide_inc = 0.0;
            for v in 0..NUM_VOICES {
                if self.voices[v].note_number >= 0.0 {
                    self.voices[v].pitch = self.voices[v].note_number;
                    self.retune_voice(v);
                }
                if self.voices[v].gate <= 0.0 {
                    self.release_envelopes(v);
                }
            }
            self.st.unison_gate = 0.0;
        } else {
            self.st.glide_final = self.st.unison_note;
            self.unison_retarget();
            if self.st.drone_active {
                self.sustained_notes_off();
                self.note_on(60, 64, 0.0);
                self.sustain_active = true;
                self.note_off(60);
            }
        }
    }

    fn set_drone(&mut self, on: bool) {
        self.st.drone_active = on;
        if on {
            let already = (0..self.active_voices as usize).any(|v| self.coll_note[v] > 0);
            if !already {
                self.note_on(60, 64, 0.0);
                self.sustain_active = true;
                self.note_off(60);
            } else {
                self.sustain_active = true;
            }
        } else {
            self.sustained_notes_off();
        }
    }

    fn set_analog(&mut self, value: f32) {
        let tune = if value > 0.0 { self.exp_e(5.0 * value) * 0.19205 } else { 0.0 };
        let mut seed: i32 = 1_234_567_890;
        let next = |seed: &mut i32| -> f32 {
            let feedback = (*seed ^ (*seed >> 5) ^ (*seed >> 13)).wrapping_shl(31);
            *seed >>= 1;
            *seed |= feedback;
            -1.0 + 3.0518e-5 * (*seed & 65535) as f32
        };
        for v in 0..NUM_VOICES {
            let r = next(&mut seed);
            self.voices[v].osc_a_rnd = 0.01 * tune * r;
            self.voices[v].osc_a_tune = self.st.osc_a_freq + self.voices[v].osc_a_rnd + self.st.tune;
            let r = next(&mut seed);
            self.voices[v].osc_b_rnd = 0.01 * tune * r;
            self.voices[v].osc_b_tune = self.st.osc_b_lof
                + self.st.osc_b_pitch
                + self.st.osc_b_fine
                + self.voices[v].osc_b_rnd
                + self.st.tune;
            let r = next(&mut seed);
            self.voices[v].filter_rnd = 0.5 * tune * r;
            self.smooth_value();
            let r = next(&mut seed);
            self.voices[v].polymod_env_rnd = 1.0 + 0.1 * tune * r;
            let r = next(&mut seed);
            self.voices[v].unison_rnd = if tune != 0.0 {
                0.035 * tune * r
            } else {
                let vi = v as i32;
                let spread = if vi & 1 != 0 { (vi + 1) >> 1 } else { -(vi >> 1) };
                0.035 * 2.0 / self.active_voices as f32 * spread as f32
            };
            self.update_pitch();
        }
    }

    fn set_pitch_bend_semitones(&mut self, semis: f32) {
        self.st.pitch_bend = semis;
        self.st.tune = self.st.master_tune + self.st.pitch_bend;
        self.retune_all_a();
        self.retune_all_b();
    }

    fn smooth_value(&mut self) {
        self.st.knob_smoothing_counter = KNOB_SMOOTHING_TIME;
        let factor = 1.0 / KNOB_SMOOTHING_TIME as f32;
        let st = &mut self.st;
        st.mixer_osc_a_inc = undenormalise((st.mixer_osc_a_final - st.mixer_osc_a) * factor);
        st.mixer_osc_b_inc = undenormalise((st.mixer_osc_b_final - st.mixer_osc_b) * factor);
        st.osc_a_pw_inc = undenormalise((st.osc_a_pw_final - st.osc_a_pw) * factor);
        st.osc_b_pw_inc = undenormalise((st.osc_b_pw_final - st.osc_b_pw) * factor);
        st.filter_env_inc = undenormalise((st.filter_envelope_final - st.filter_env) * factor);
        st.filter_keyboard_inc = undenormalise((st.filter_keyboard_final - st.filter_keyboard) * factor);
        let fin = 35.0 * (1.0 - st.filter_keyboard_final) + st.filter_cutoff + 4.5 * st.filter_res;
        st.filter_event_inc = undenormalise((fin - st.filter_event) * factor);
    }

    fn smoother(&mut self) {
        self.st.smoother_count = ((0.02 * self.sr) as i32).max(1);
        let factor = 1.0 / self.st.smoother_count as f32;
        let st = &mut self.st;
        st.volume_inc = undenormalise((st.volume_final - st.volume_smooth) * factor);
        st.delay_wet_inc = undenormalise((st.delay_wet_final - st.delay_wet_smooth) * factor);
        st.delay_dry_inc = undenormalise((st.delay_dry_final - st.delay_dry_smooth) * factor);
        st.delay_feedback_inc = undenormalise((st.delay_feedback_final - st.delay_feedback_smooth) * factor);
    }

    fn update_all_tau_dependent(&mut self) {
        self.st.delay_depth = self.st.delay_depth_knob * self.sr;
        self.compute_delay_times();
        self.st.noise_filter_freq = self.pitch_to_freq(50.0) * self.tau_filter;
        self.st.filter1_hpf = self.pitch_to_freq(-40.0) * self.tau_filter;
    }

    fn compute_delay_times(&mut self) {
        let time = (self.st.delay_time * self.sr + 0.5) as i32 as f32;
        let s = self.st.delay_spread;
        let mut t = if self.st.delay_sync {
            [time * (1.0 - s), time * (1.0 - 0.5 * s), time * (1.0 + 0.5 * s), time * (1.0 + s)]
        } else {
            [time * (1.0 - s), time * (1.0 - 0.4 * s), time * (1.0 + 0.5 * s), time * (1.0 + 0.9 * s)]
        };
        let depth = self.st.delay_depth;
        let limit = (DELAY_LEN - 1) as f32 - depth;
        for x in &mut t {
            if *x < depth {
                *x = depth;
            }
            if *x > limit {
                *x = limit;
            }
        }
        self.st.delay_time_n = t;
    }

    // ---- voice allocation -----------------------------------------------------------------

    fn sustained_notes_off(&mut self) {
        self.sustain_active = false;
        for i in 0..self.active_voices as usize {
            if self.coll_sustain[i] && !self.coll_hold[i] {
                self.coll_sustain[i] = false;
                self.trigger_note_off(i);
                self.release_voice(i);
                self.coll_note[i] = NOTE_OFF_MARKER - self.coll_note[i];
            }
        }
    }

    fn count_gated(&self) -> i32 {
        (0..self.active_voices as usize).filter(|&v| self.voices[v].gate > 0.0).count() as i32
    }

    fn trigger_note_on(&mut self, voice: usize, vel: i32, detune: f32) {
        let note_pitch = self.coll_note[voice];
        self.voices[voice].note_number = note_pitch as f32;
        let scaled_pitch = self.voices[voice].note_number + detune;
        let velf = vel as f32;

        if self.st.unison_active {
            self.st.unison_note = note_pitch as f32;
            self.st.glide_final = scaled_pitch;
            self.unison_retarget();
            self.st.unison_gate = 1.0;
            let num_active = self.count_gated();
            if self.st.repeat_active {
                if num_active == 0 {
                    self.st.lfo_phase = 1.0;
                }
            } else if num_active == 0 {
                for v in 0..self.active_voices as usize {
                    if self.voices[v].env_a_out < 0.0 {
                        self.voices[v].env_a_out = 0.0;
                    }
                    self.gate_on_envelopes(v, velf);
                }
            } else {
                let st = self.st;
                let peak_a = 0.5 + st.velocity_amp * (velf * 0.0078125 - 0.5);
                let peak_f = 0.5 + st.velocity_filter * (velf * 0.0078125 - 0.5);
                for v in 0..self.active_voices as usize {
                    let vo = &mut self.voices[v];
                    vo.env_a_peak = peak_a;
                    if vo.env_a_stage == 0 && vo.env_a_out < peak_a {
                        vo.env_a_inc = peak_a * st.env_a_att;
                    } else {
                        vo.env_a_stage = 1;
                        vo.env_a_fac = st.env_a_d_fac;
                        vo.env_a_level = (vo.env_a_peak - ENV_A_OFFSET) * st.env_a_sus + ENV_A_OFFSET;
                        vo.env_a_sdif = vo.env_a_out - vo.env_a_level;
                    }
                    vo.env_f_peak = peak_f;
                    if vo.env_f_stage == 0 && vo.env_f_out < peak_f {
                        vo.env_f_inc = peak_f * st.env_f_att;
                        vo.env_f_sdif = 1.0;
                    } else {
                        vo.env_f_stage = 1;
                        vo.env_f_fac = st.env_f_d_fac;
                        vo.env_f_level = vo.env_f_peak * st.env_f_sus;
                        vo.env_f_sdif = vo.env_f_out - vo.env_f_level;
                    }
                }
            }
        } else {
            if self.st.repeat_active {
                if self.count_gated() == 0 {
                    self.st.lfo_phase = 1.0;
                }
            } else {
                self.gate_on_envelopes(voice, velf);
            }
            self.voices[voice].pitch = scaled_pitch;
            self.retune_voice(voice);
            self.st.unison_note = note_pitch as f32;
        }
        self.voices[voice].gate = velf;
    }

    fn trigger_note_off(&mut self, voice: usize) {
        let note_pitch = self.coll_note[voice];
        self.voices[voice].note_number = note_pitch as f32;

        if self.st.unison_active {
            if note_pitch as f32 != self.st.unison_note {
                self.voices[voice].gate = 0.0;
                return;
            }
            let mut num_active = 0;
            let mut nearest = 1000.0_f32;
            for v in 0..self.active_voices as usize {
                if self.voices[v].gate > 0.0 {
                    num_active += 1;
                    let best = (note_pitch as f32 - nearest) as i32;
                    let curr = (note_pitch as f32 - self.voices[v].note_number) as i32;
                    if curr * curr < best * best && v != voice {
                        nearest = self.voices[v].note_number;
                    }
                }
            }
            if self.voices[voice].gate > 0.0 {
                if num_active == 1 {
                    for v in 0..self.active_voices as usize {
                        self.release_envelopes(v);
                    }
                    self.st.unison_gate = 0.0;
                } else if num_active > 1 {
                    self.st.unison_note = nearest;
                    self.st.glide_final = nearest;
                    self.unison_retarget();
                }
            }
        } else {
            self.release_envelopes(voice);
        }
        self.voices[voice].gate = 0.0;
    }

    fn insert_after(&mut self, dest: usize, source: usize) {
        if source == dest {
            return;
        }
        let sp = wrapv(self.coll_prev[source]);
        let sn = wrapv(self.coll_next[source]);
        self.coll_next[sp] = self.coll_next[source];
        self.coll_prev[sn] = self.coll_prev[source];
        self.coll_next[source] = self.coll_next[dest];
        self.coll_prev[source] = dest as i32;
        let dn = wrapv(self.coll_next[dest]);
        self.coll_prev[dn] = source as i32;
        self.coll_next[dest] = source as i32;
    }

    fn insert_before(&mut self, dest: usize, source: usize) {
        if source != dest {
            let d = wrapv(self.coll_prev[dest]);
            self.insert_after(d, source);
        }
    }

    fn release_voice(&mut self, v: usize) {
        if self.youngest_off_voice == -1 {
            self.insert_before(wrapv(self.oldest_voice), v);
            self.oldest_voice = v as i32;
        } else {
            self.insert_after(wrapv(self.youngest_off_voice), v);
        }
        self.youngest_off_voice = v as i32;
    }

    fn allocate_voice(&mut self, last: i32, note: i32) -> usize {
        for v in 0..self.active_voices {
            let n = self.coll_note[v as usize];
            if n == note || n == NOTE_OFF_MARKER - note {
                let s = v;
                if s == self.oldest_voice {
                    self.oldest_voice = self.coll_next[wrapv(self.oldest_voice)];
                    if s == self.youngest_off_voice {
                        self.youngest_off_voice = -1;
                    }
                } else if s == self.youngest_off_voice {
                    self.youngest_off_voice = self.coll_prev[wrapv(self.youngest_off_voice)];
                }
                self.insert_before(wrapv(last), wrapv(s));
                return wrapv(s);
            }
        }
        if self.youngest_off_voice >= 0 {
            let s = wrapv(self.oldest_voice);
            self.oldest_voice = self.coll_next[wrapv(self.oldest_voice)];
            if s as i32 == self.youngest_off_voice {
                self.youngest_off_voice = -1;
            }
            self.insert_before(wrapv(last), s);
            return s;
        }
        let mut s = self.coll_prev[wrapv(last)];
        let mut v = s;
        let target = self.coll_prev[wrapv(self.oldest_voice)];
        let mut guard = 0;
        loop {
            s = v;
            v = self.coll_prev[wrapv(v)];
            guard += 1;
            if v == target || guard > NUM_VOICES * 2 {
                break;
            }
        }
        if s == self.oldest_voice {
            self.oldest_voice = self.coll_next[wrapv(self.oldest_voice)];
        }
        self.insert_before(wrapv(last), wrapv(s));
        wrapv(s)
    }

    fn update_pitch(&mut self) {
        if self.st.unison_active {
            self.st.glide_final = self.st.unison_note;
            self.unison_retarget();
        } else {
            for v in 0..NUM_VOICES {
                if self.voices[v].note_number >= 0.0 {
                    self.voices[v].pitch = self.voices[v].note_number;
                }
                self.retune_voice(v);
            }
        }
    }

    fn init_voice_queue(&mut self) {
        for i in 0..NUM_VOICES {
            self.coll_sustain[i] = false;
            self.coll_hold[i] = false;
            self.trigger_note_off(i);
            self.coll_note[i] = NOTE_OFF_MARKER;
        }
        for i in 0..NUM_VOICES {
            self.coll_prev[i] = i as i32 - 1;
            self.coll_next[i] = i as i32 + 1;
        }
        self.coll_prev[0] = self.active_voices - 1;
        self.coll_next[wrapv(self.active_voices - 1)] = 0;
        self.youngest_off_voice = self.active_voices - 1;
        self.oldest_voice = 0;
        self.sustain_active = false;
        if self.st.drone_active {
            self.note_on(60, 64, 0.0);
            self.sustain_active = true;
            self.note_off(60);
        }
    }

    fn all_sound_off(&mut self) {
        for i in 0..NUM_VOICES {
            let fe = self.st.filter_event;
            let v = &mut self.voices[i];
            v.gate = 0.0;
            v.note_number = 255.0;
            v.osc_a_phase = (i as f32 * 1.97) % 2.0 - 1.0;
            v.osc_b_phase = (i as f32 * 1.87) % 2.0 - 1.0;
            v.osc_a_saw_aa2 = 0.0;
            v.osc_a_pulse_aa2 = 0.0;
            v.osc_b_saw_aa2 = 0.0;
            v.osc_b_pulse_aa2 = 0.0;
            v.filter_bpf = 0.0;
            v.filter_lpf = 0.0;
            v.filter_n_bpf = 0.0;
            v.filter_n_lpf = 0.0;
            v.env_a_out = 0.0;
            v.env_a_sdif = 0.0;
            v.env_a_level = 0.0;
            v.env_f_out = 0.0;
            v.is_active = false;
            v.filter_event = fe + v.filter_rnd;
        }
        self.st.unison_note = 36.0;
        self.delay_buffer.fill(0.0);
        self.set_pitch_bend_semitones(0.0);
        self.init_voice_queue();
    }

    fn note_on(&mut self, note: i32, vel: i32, detune: f32) {
        let v = self.allocate_voice(self.oldest_voice, note);
        self.coll_note[v] = note;
        self.voices[v].mpe_pressure = 0.0;
        self.voices[v].mpe_pitch_offset = 0.0;
        self.voices[v].mpe_timbre = 0.0;
        self.trigger_note_on(v, vel, detune);
        self.coll_sustain[v] = false;
        self.coll_hold[v] = false;
    }

    fn note_off(&mut self, note: i32) {
        for v in 0..self.active_voices as usize {
            if self.coll_note[v] == note {
                if self.sustain_active {
                    self.coll_sustain[v] = true;
                }
                if !(self.coll_sustain[v] || self.coll_hold[v]) {
                    self.trigger_note_off(v);
                    self.release_voice(v);
                    self.coll_note[v] = NOTE_OFF_MARKER - note;
                }
            }
        }
    }

    // ---- patch handling -------------------------------------------------------------------

    /// Load a whole patch of raw values (`p::*` order).
    pub fn load_patch(&mut self, values: &[f32; POLY5_PARAM_COUNT]) {
        // The LFO shape buttons are stateful; start from all-off like a fresh instrument.
        self.st.lfo_saw_a = 0.0;
        self.st.lfo_triangle_a = 0.0;
        self.st.lfo_pulse_a = 0.0;
        self.st.lfo_sh_a = 0.0;
        self.st.lfo_const = 0.0;
        for &id in APPLY_ORDER.iter() {
            let v = POLY5_PARAM_SPECS[id as usize].clamp(values[id as usize]);
            self.params[id as usize] = v;
            self.apply_param(id, v);
        }
    }

    fn reapply_all(&mut self) {
        let vals = self.params;
        self.load_patch(&vals);
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                let vel = (velocity.clamp(0.0, 1.0) * 128.0) as i32;
                if vel > 0 {
                    self.note_on(note as i32, vel, 0.0);
                } else {
                    self.note_off(note as i32);
                }
            }
            SympEventKind::NoteOff { note } => self.note_off(note as i32),
            SympEventKind::PitchBend { semitones } => self.set_pitch_bend_semitones(semitones.clamp(-24.0, 24.0)),
            SympEventKind::PolyPressure { note, pressure } => {
                let p = pressure.clamp(0.0, 1.0);
                for v in 0..self.active_voices as usize {
                    if self.voices[v].is_active && self.coll_note[v] == note as i32 {
                        self.voices[v].mpe_pressure = p;
                    }
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                let st = semitones.clamp(-48.0, 48.0);
                for v in 0..self.active_voices as usize {
                    if self.voices[v].is_active && self.coll_note[v] == note as i32 {
                        self.voices[v].mpe_pitch_offset = st;
                        self.retune_voice(v);
                    }
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                let t = value.clamp(-1.0, 1.0);
                for v in 0..self.active_voices as usize {
                    if self.voices[v].is_active && self.coll_note[v] == note as i32 {
                        self.voices[v].mpe_timbre = t;
                    }
                }
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => {
                    let v = value.clamp(0.0, 1.0) * 100.0;
                    self.params[p::MOD_WHEEL as usize] = v;
                    self.st.modulation_wheel = v * 0.05;
                }
                64 => {
                    if value > 0.5 {
                        self.sustain_active = true;
                    } else {
                        self.sustained_notes_off();
                    }
                }
                74 => self.set_param(p::FILTER_CUTOFF, value.clamp(0.0, 1.0) * 100.0),
                71 => self.set_param(p::FILTER_RES, value.clamp(0.0, 1.0) * 100.0),
                120 | 123 => self.all_sound_off(),
                _ => {}
            },
            SympEventKind::ChannelPressure { .. } => {}
            SympEventKind::ParamSet { .. } => {}
        }
    }

    // ---- audio ----------------------------------------------------------------------------

    pub fn render(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev = 0usize;
        for i in 0..n {
            while ev < events.len() && events[ev].sample_offset as usize <= i {
                self.handle_event(events[ev].kind);
                ev += 1;
            }
            let (l0, r0) = self.tick();
            let (l1, r1) = self.tick();
            let l = self.decim_l.process(l0, l1);
            let r = self.decim_r.process(r0, r1);
            out_l[i] = soft_clip(l * OUTPUT_TRIM);
            out_r[i] = soft_clip(r * OUTPUT_TRIM);
        }
        while ev < events.len() {
            self.handle_event(events[ev].kind);
            ev += 1;
        }
    }

    #[inline]
    fn tick(&mut self) -> (f32, f32) {
        let tau = self.tau;
        let active = self.active_voices as usize;
        let lfo_pulse;
        let lfo_saw;
        let lfo_tri;

        // ---- LFO -------------------------------------------------------------------------
        {
            let inc = self.st.lfo_freq * tau;
            self.st.lfo_phase += inc;
            if self.st.lfo_pulse_sign {
                let diff = 1.0 - self.st.lfo_phase;
                if diff > 0.5 * inc {
                    lfo_pulse = self.st.lfo_pulse_a;
                    lfo_saw = self.st.lfo_saw_a * self.st.lfo_phase;
                    lfo_tri = self.st.lfo_triangle_a * (2.0 * self.st.lfo_phase - 1.5);
                } else {
                    let diff_inc = 0.5 + diff / inc;
                    lfo_pulse = self.st.lfo_pulse_a * diff_inc;
                    lfo_saw = self.st.lfo_saw_a * (diff_inc - diff);
                    lfo_tri = self.st.lfo_triangle_a * (0.5 - inc);
                    self.st.lfo_phase -= 1.0;
                    self.st.lfo_pulse_sign = false;
                    self.st.lfo_sh = self.st.lfo_sh_a * self.st.noise_filter_lpf;
                    if self.st.repeat_active {
                        for v in 0..active {
                            if self.voices[v].gate > 0.0 || self.st.unison_gate != 0.0 {
                                let g = self.voices[v].gate;
                                self.gate_on_envelopes(v, g);
                            }
                        }
                    }
                }
            } else {
                let diff = 0.5 - self.st.lfo_phase;
                if diff > 0.5 * inc {
                    lfo_pulse = 0.0;
                    lfo_tri = self.st.lfo_triangle_a * (0.5 - 2.0 * self.st.lfo_phase);
                } else {
                    lfo_pulse = self.st.lfo_pulse_a * (0.5 - diff / inc);
                    lfo_tri = self.st.lfo_triangle_a * (-0.5 + inc);
                    self.st.lfo_pulse_sign = true;
                    if self.st.repeat_active {
                        for v in 0..active {
                            if !self.voices[v].is_active {
                                continue;
                            }
                            if self.voices[v].gate > 0.0 || self.st.unison_gate != 0.0 {
                                self.release_envelopes(v);
                            }
                        }
                    }
                }
                lfo_saw = self.st.lfo_saw_a * self.st.lfo_phase;
            }
        }

        // ---- Noise (31-bit LFSR) ---------------------------------------------------------
        let noise_white;
        {
            let mut w = self.st.noise_mem;
            let mut fb = (w ^ (w >> 5) ^ (w >> 13)) << 31;
            fb &= 0xFFFF_FFFF;
            w >>= 1;
            w |= fb;
            noise_white = -0.5 + (w & 1) as f32;
            self.st.noise_mem = w;
        }
        {
            let hpf = noise_white - self.st.noise_filter_lpf;
            self.st.noise_filter_lpf += hpf * self.st.noise_filter_freq;
        }
        let noise_filtered = self.st.noise_filter_lpf;

        // ---- Wheel-mod mixer -------------------------------------------------------------
        let in1 = lfo_pulse + lfo_saw + lfo_tri + self.st.lfo_sh + self.st.lfo_const;
        let wheel_mod = (in1 + self.st.lfo_noise_mix * (noise_filtered - in1)) * self.st.modulation_wheel;
        let pulse_width_a = self.st.osc_a_pw + self.st.osc_a_pw_wm * wheel_mod;
        let pulse_width_b = (self.st.osc_b_pw + self.st.osc_b_pw_wm * wheel_mod).clamp(-1.0, 1.0);
        let wm_osc_a_fm = self.st.osc_a_fm_wm * wheel_mod;
        let wm_osc_b_fm = self.st.osc_b_fm_wm * wheel_mod;
        let wm_filt = self.st.filter_wm * wheel_mod;

        // ---- Control rate ----------------------------------------------------------------
        self.st.control_count -= 1.0;
        if self.st.control_count <= 0.0 {
            self.st.control_count = CONTROL_PERIOD;
            if self.st.knob_smoothing_counter != 0 {
                self.st.knob_smoothing_counter -= 1;
                let st = &mut self.st;
                st.mixer_osc_a += st.mixer_osc_a_inc;
                st.mixer_osc_b += st.mixer_osc_b_inc;
                st.osc_a_saw_a = st.mixer_osc_a * st.osc_a_saw_active;
                st.osc_a_pw += st.osc_a_pw_inc;
                st.osc_b_pw += st.osc_b_pw_inc;
                st.filter_event += st.filter_event_inc;
                let fe = st.filter_event;
                for v in 0..active {
                    self.voices[v].filter_event = fe + self.voices[v].filter_rnd;
                }
                self.st.filter_env += self.st.filter_env_inc;
                self.st.filter_keyboard += self.st.filter_keyboard_inc;
            }

            if self.st.glide_inc != 0.0 {
                self.st.glide_out += self.st.glide_inc;
                if (self.st.glide_out - self.st.glide_final) * self.st.glide_inc > 0.0 {
                    self.st.glide_out = self.st.glide_final;
                    self.st.glide_inc = 0.0;
                }
                for v in 0..active {
                    self.voices[v].pitch = self.st.glide_out + self.voices[v].unison_rnd;
                    self.retune_voice(v);
                }
            }

            for v in 0..active {
                if !self.voices[v].is_active {
                    continue;
                }
                let target = self.pitch_to_freq(
                    wm_filt
                        + self.st.filter_env * self.voices[v].env_f_out
                        + self.voices[v].filter_event
                        + self.st.filter_keyboard * self.voices[v].pitch
                        + self.voices[v].mpe_pressure * 18.0
                        + self.voices[v].mpe_timbre * 12.0,
                );
                let vo = &mut self.voices[v];
                vo.filter_f_inc = (target - vo.filter_f_smooth) * (0.8 / CONTROL_PERIOD);
                if vo.env_a_out < 0.0 {
                    vo.env_a_out = 0.0;
                    vo.env_a_sdif = 0.0;
                    vo.env_a_level = 0.0;
                    vo.env_f_out = 0.0;
                    vo.is_active = false;
                } else if vo.env_a_sdif < 0.0001 && vo.env_a_sdif > -0.0001 {
                    vo.env_a_sdif = 0.0;
                    vo.env_a_level = vo.env_a_out;
                }
                if vo.env_f_sdif < 0.0001 && vo.env_f_sdif > -0.0001 {
                    vo.env_f_sdif = 0.0;
                    vo.env_f_level = vo.env_f_out;
                }
                if vo.filter1_hp_lpf * vo.filter1_hp_lpf < 0.000_000_1 {
                    vo.filter1_hp_lpf = 0.0;
                }
            }

            if self.st.delay_active {
                let mut tri = 0.0;
                let lanes = if self.st.delay_sync { 1 } else { 4 };
                for k in 0..4 {
                    if k < lanes {
                        let pos = &mut self.st.delay_lfo_pos[k];
                        *pos += self.st.delay_rate_n[k] * (4.0 * CONTROL_PERIOD) * tau;
                        tri = if *pos > 1.0 {
                            if *pos > 3.0 {
                                *pos -= 4.0;
                                *pos
                            } else {
                                2.0 - *pos
                            }
                        } else {
                            *pos
                        };
                    }
                    let fin = self.st.delay_time_n[k] + self.st.delay_depth * tri;
                    self.st.delay_time_inc[k] = (fin - self.st.delay_time_mod[k]) * tau * 25.0;
                }
            }
        }

        // ---- Voices ----------------------------------------------------------------------
        let mut voice_output = 0.0_f32;
        let st = self.st;
        let filter_version = self.filter_version;
        let tau_filter = self.tau_filter;
        let pi_over_sr = self.pi_over_sr;

        for v in 0..active {
            if !self.voices[v].is_active {
                continue;
            }

            // Envelopes
            {
                let vo = &mut self.voices[v];
                if vo.env_a_stage != 0 {
                    vo.env_a_sdif *= vo.env_a_fac;
                    vo.env_a_out = vo.env_a_level + vo.env_a_sdif;
                } else {
                    vo.env_a_out += vo.env_a_inc;
                    if vo.env_a_out > vo.env_a_peak {
                        vo.env_a_out = vo.env_a_peak;
                        vo.env_a_stage = 1;
                        vo.env_a_fac = st.env_a_d_fac;
                        vo.env_a_level = (vo.env_a_peak - ENV_A_OFFSET) * st.env_a_sus + ENV_A_OFFSET;
                        vo.env_a_sdif = vo.env_a_peak - vo.env_a_level;
                    }
                }
            }
            let mut retarget_filter = false;
            {
                let vo = &mut self.voices[v];
                if vo.env_f_stage != 0 {
                    vo.env_f_sdif *= vo.env_f_fac;
                    vo.env_f_out = vo.env_f_level + vo.env_f_sdif;
                } else {
                    vo.env_f_out += vo.env_f_inc;
                    if vo.env_f_out > vo.env_f_peak {
                        vo.env_f_out = vo.env_f_peak;
                        vo.env_f_stage = 1;
                        vo.env_f_fac = st.env_f_d_fac;
                        vo.env_f_level = vo.env_f_peak * st.env_f_sus;
                        vo.env_f_sdif = vo.env_f_peak - vo.env_f_level;
                        retarget_filter = true;
                    }
                }
            }
            if retarget_filter {
                let vo = self.voices[v];
                let target = self.pitch_to_freq(
                    wm_filt
                        + st.filter_env * vo.env_f_out
                        + vo.filter_event
                        + st.filter_keyboard * vo.pitch
                        + vo.mpe_pressure * 18.0
                        + vo.mpe_timbre * 12.0,
                );
                self.voices[v].filter_f_inc = (target - vo.filter_f_smooth) * (0.8 / CONTROL_PERIOD);
            }

            let vo = &mut self.voices[v];

            // Oscillator B
            let mut osc_b_saw = 0.0_f32;
            let mut osc_b_pulse = 0.0_f32;
            let mut osc_b_tri = 0.0_f32;
            let mut sync_now = false;
            let mut osc_sync_x = 0.0_f32;
            {
                let mut f = (vo.osc_b_f + vo.osc_b_f * wm_osc_b_fm) * tau;
                let mut ph = vo.osc_b_phase;
                f = f.max(0.0);
                if f >= 1.0 {
                    ph = 0.0;
                } else {
                    ph += f;
                    if ph >= 1.0 {
                        sync_now = st.osc_sync_active;
                        ph -= 2.0;
                        let d = 1.0 + ph;
                        let f_rcp = 1.0 / f;
                        let x = d * f_rcp;
                        let x_1 = x - 1.0;
                        osc_sync_x = x;
                        let aa_dn_1 = 2.0 - x * x;
                        let y_saw = ph + vo.osc_b_saw_aa2 + aa_dn_1;
                        let aa_dn_2 = x_1 * x_1;
                        vo.osc_b_saw_aa2 = aa_dn_2;
                        osc_b_saw = st.osc_b_saw_a * (y_saw + 1.0);

                        if st.osc_b_pulse_a != 0.0 {
                            let ph2 = ph - pulse_width_b;
                            let ph2_sign = sign(ph2);
                            let ph3 = get_phase(ph2);
                            let mut pulse_aa_2 = vo.osc_b_pulse_aa2;
                            if ph3 * (ph3 - f) < 0.0 {
                                let x3 = ph3.abs() * f_rcp;
                                let x3_1 = x3 - 1.0;
                                let aa_up_1 = 2.0 - x3 * x3;
                                let aa_up_2 = x3_1 * x3_1;
                                let y_pulse = ph2_sign + pulse_aa_2 + aa_dn_1 - aa_up_1;
                                pulse_aa_2 = aa_dn_2 - aa_up_2;
                                osc_b_pulse = 0.5 - 0.5 * y_pulse;
                            } else {
                                let y_pulse = ph2_sign + pulse_aa_2 + aa_dn_1;
                                pulse_aa_2 = aa_dn_2;
                                osc_b_pulse = 0.5 - 0.5 * y_pulse;
                            }
                            vo.osc_b_pulse_aa2 = pulse_aa_2;
                        }

                        if st.osc_b_tri_a {
                            let aa_top = x * (2.0 - x) - 1.0;
                            if ph * (ph - f) < 0.0 {
                                let aa_btm = 1.0 - f_rcp * (2.0 + f_rcp);
                                osc_b_tri = 0.5 - (0.5 * f - ph) - f * (aa_top - aa_btm);
                            } else {
                                osc_b_tri = 0.5 - (0.5 * f - ph) - f * aa_top;
                            }
                        }
                    } else {
                        let y_saw = ph + vo.osc_b_saw_aa2;
                        vo.osc_b_saw_aa2 = 0.0;
                        osc_b_saw = st.osc_b_saw_a * (y_saw + 1.0);

                        if st.osc_b_pulse_a != 0.0 {
                            let ph2 = ph - pulse_width_b;
                            let ph2_sign = sign(ph2);
                            let ph3 = get_phase(ph2);
                            let mut pulse_aa_2 = vo.osc_b_pulse_aa2;
                            if ph3 * (ph3 - f) < 0.0 {
                                let x3 = ph3.abs() / f;
                                let x3_1 = x3 - 1.0;
                                let aa_up_1 = 2.0 - x3 * x3;
                                let aa_up_2 = x3_1 * x3_1;
                                let y_pulse = ph2_sign + pulse_aa_2 - aa_up_1;
                                pulse_aa_2 = -aa_up_2;
                                osc_b_pulse = 0.5 - 0.5 * y_pulse;
                            } else {
                                let y_pulse = ph2_sign + pulse_aa_2;
                                pulse_aa_2 = 0.0;
                                osc_b_pulse = 0.5 - 0.5 * y_pulse;
                            }
                            vo.osc_b_pulse_aa2 = pulse_aa_2;
                        }

                        if st.osc_b_tri_a {
                            let ph_sign = sign(ph);
                            if ph * (ph - f) < 0.0 {
                                let x5 = ph.abs() / f;
                                let aa_btm = x5 * (2.0 - x5) - 1.0;
                                osc_b_tri = 0.5 + ph_sign * (0.5 * f - ph) + f * aa_btm;
                            } else {
                                osc_b_tri = 0.5 + ph_sign * (0.5 * f - ph);
                            }
                        }
                    }
                }
                vo.osc_b_phase = ph;
            }

            // Poly-Mod
            let osc_b_pulse_tri = osc_b_pulse + osc_b_tri;
            let poly_mod = st.polymod_osc_b * (osc_b_saw + osc_b_pulse_tri)
                + st.polymod_env_f * (vo.env_f_out * vo.polymod_env_rnd);

            // Oscillator A
            let mut osc_a_saw = 0.0_f32;
            let mut osc_a_pulse = 0.0_f32;
            {
                let mut f = (vo.osc_a_f + vo.osc_a_f * (wm_osc_a_fm + st.osc_a_fm_pm * poly_mod)) * tau;
                f = f.max(0.0);
                let mut ph = vo.osc_a_phase;
                let ph_pwm_clamped = (pulse_width_a + st.osc_a_pw_pm * poly_mod).clamp(-1.0, 1.0);

                if f >= 1.0 {
                    ph = 0.0;
                } else {
                    ph += f;
                    if sync_now {
                        let x_snc = osc_sync_x;
                        let x_snc_1 = x_snc - 1.0;
                        let d_snc = x_snc * f;
                        let snc_ph = d_snc - 1.0;
                        let ph_adj = ph - d_snc;

                        if ph_adj >= 1.0 {
                            ph -= 2.0;
                            let d = 1.0 - ph.abs();
                            let f_rcp = 1.0 / f;
                            let x = d * f_rcp;
                            let x_1 = x - 1.0;
                            let mut ph2 = ph;
                            let ph_snc_change = snc_ph - ph;
                            ph += ph_snc_change;
                            let snc_aa_amp = -0.5 * ph_snc_change;
                            let aa_dn_1 = 2.0 - x * x;
                            let aa_snc_1 = 2.0 - x_snc * x_snc;
                            let aa_snc_1_saw = aa_snc_1 * snc_aa_amp;
                            let aa_dn_2 = x_1 * x_1;
                            let aa_snc_2 = x_snc_1 * x_snc_1;
                            let aa_snc_2_saw = aa_snc_2 * snc_aa_amp;
                            let y_saw = ph + vo.osc_a_saw_aa2 + aa_dn_1 + aa_snc_1_saw;
                            vo.osc_a_saw_aa2 = aa_dn_2 + aa_snc_2_saw;
                            osc_a_saw = st.osc_a_saw_a * y_saw;

                            if st.osc_a_pulse_active {
                                let ph_pwm = ph_pwm_clamped;
                                ph2 -= ph_pwm;
                                let ph3 = get_phase(ph2);
                                let ph4 = ph2 + ph_snc_change;
                                let (aa_up_snc_1, aa_up_snc_2) = if ph4 * (ph4 + ph_snc_change - f) < 0.0 {
                                    let x4 = ph4.abs() * f_rcp;
                                    let x4_1 = x4 - 1.0;
                                    (2.0 - x4 * x4, x4_1 * x4_1)
                                } else {
                                    (0.0, 0.0)
                                };
                                let (aa_snc_1_pulse, aa_snc_2_pulse) =
                                    if ph2 - d_snc > 0.0 { (aa_snc_1, aa_snc_2) } else { (0.0, 0.0) };
                                let ph2_sign = sign(ph - ph_pwm);
                                let mut pulse_aa_2 = vo.osc_a_pulse_aa2;
                                if (ph3 - d_snc) * (ph3 - f) < 0.0 {
                                    let x3 = ph3.abs() * f_rcp;
                                    let x3_1 = x3 - 1.0;
                                    let aa_up_1 = 2.0 - x3 * x3;
                                    let aa_up_2 = x3_1 * x3_1;
                                    let y_pulse =
                                        ph2_sign + pulse_aa_2 + aa_dn_1 - aa_up_1 - aa_up_snc_1 + aa_snc_1_pulse;
                                    pulse_aa_2 = aa_dn_2 - aa_up_2 - aa_up_snc_2 + aa_snc_2_pulse;
                                    osc_a_pulse = st.mixer_osc_a * y_pulse;
                                } else {
                                    let y_pulse = ph2_sign + pulse_aa_2 + aa_dn_1 - aa_up_snc_1 + aa_snc_1_pulse;
                                    pulse_aa_2 = aa_dn_2 - aa_up_snc_2 + aa_snc_2_pulse;
                                    osc_a_pulse = st.mixer_osc_a * y_pulse;
                                }
                                vo.osc_a_pulse_aa2 = pulse_aa_2;
                            }
                        } else {
                            let mut ph2 = ph;
                            let ph_snc_change = snc_ph - ph;
                            ph += ph_snc_change;
                            let snc_aa_amp = -0.5 * ph_snc_change;
                            let aa_snc_1 = 2.0 - x_snc * x_snc;
                            let aa_snc_1_saw = aa_snc_1 * snc_aa_amp;
                            let aa_snc_2 = x_snc_1 * x_snc_1;
                            let aa_snc_2_saw = aa_snc_2 * snc_aa_amp;
                            let y_saw = ph + vo.osc_a_saw_aa2 + aa_snc_1_saw;
                            vo.osc_a_saw_aa2 = aa_snc_2_saw;
                            osc_a_saw = st.osc_a_saw_a * y_saw;

                            if st.osc_a_pulse_active {
                                let ph_pwm = ph_pwm_clamped;
                                ph2 -= ph_pwm;
                                let ph3 = get_phase(ph2);
                                let ph4 = ph2 + ph_snc_change;
                                let (aa_up_snc_1, aa_up_snc_2) = if ph4 * (ph4 + ph_snc_change - f) < 0.0 {
                                    let x4 = ph4.abs() / f;
                                    let x4_1 = x4 - 1.0;
                                    (2.0 - x4 * x4, x4_1 * x4_1)
                                } else {
                                    (0.0, 0.0)
                                };
                                let (aa_snc_1_pulse, aa_snc_2_pulse) =
                                    if ph2 - d_snc > 0.0 { (aa_snc_1, aa_snc_2) } else { (0.0, 0.0) };
                                let ph2_sign = sign(ph - ph_pwm);
                                let mut pulse_aa_2 = vo.osc_a_pulse_aa2;
                                if (ph3 - d_snc) * (ph3 - f) < 0.0 {
                                    let x3 = ph3.abs() / f;
                                    let x3_1 = x3 - 1.0;
                                    let aa_up_1 = 2.0 - x3 * x3;
                                    let aa_up_2 = x3_1 * x3_1;
                                    let y_pulse = ph2_sign + pulse_aa_2 - aa_up_1 - aa_up_snc_1 + aa_snc_1_pulse;
                                    pulse_aa_2 = -aa_up_2 - aa_up_snc_2 + aa_snc_2_pulse;
                                    osc_a_pulse = st.mixer_osc_a * y_pulse;
                                } else {
                                    let y_pulse = ph2_sign + pulse_aa_2 - aa_up_snc_1 + aa_snc_1_pulse;
                                    pulse_aa_2 = -aa_up_snc_2 + aa_snc_2_pulse;
                                    osc_a_pulse = st.mixer_osc_a * y_pulse;
                                }
                                vo.osc_a_pulse_aa2 = pulse_aa_2;
                            }
                        }
                    } else if ph >= 1.0 {
                        ph -= 2.0;
                        let d = 1.0 + ph;
                        let f_rcp = 1.0 / f;
                        let x = d * f_rcp;
                        let x_1 = x - 1.0;
                        let aa_dn_1 = 2.0 - x * x;
                        let aa_dn_2 = x_1 * x_1;
                        let y_saw = ph + vo.osc_a_saw_aa2 + aa_dn_1;
                        vo.osc_a_saw_aa2 = aa_dn_2;
                        osc_a_saw = st.osc_a_saw_a * y_saw;

                        if st.osc_a_pulse_active {
                            let ph2 = ph - ph_pwm_clamped;
                            let ph2_sign = sign(ph2);
                            let ph3 = get_phase(ph2);
                            let mut pulse_aa_2 = vo.osc_a_pulse_aa2;
                            if ph3 * (ph3 - f) < 0.0 {
                                let x3 = ph3.abs() * f_rcp;
                                let x3_1 = x3 - 1.0;
                                let aa_up_1 = 2.0 - x3 * x3;
                                let aa_up_2 = x3_1 * x3_1;
                                let y_pulse = ph2_sign + pulse_aa_2 + aa_dn_1 - aa_up_1;
                                pulse_aa_2 = aa_dn_2 - aa_up_2;
                                osc_a_pulse = st.mixer_osc_a * y_pulse;
                            } else {
                                let y_pulse = ph2_sign + pulse_aa_2 + aa_dn_1;
                                pulse_aa_2 = aa_dn_2;
                                osc_a_pulse = st.mixer_osc_a * y_pulse;
                            }
                            vo.osc_a_pulse_aa2 = pulse_aa_2;
                        }
                    } else {
                        let y_saw = ph + vo.osc_a_saw_aa2;
                        vo.osc_a_saw_aa2 = 0.0;
                        osc_a_saw = st.osc_a_saw_a * y_saw;

                        if st.osc_a_pulse_active {
                            let ph2 = ph - ph_pwm_clamped;
                            let ph2_sign = sign(ph2);
                            let ph3 = get_phase(ph2);
                            let mut pulse_aa_2 = vo.osc_a_pulse_aa2;
                            if ph3 * (ph3 - f) < 0.0 {
                                let x3 = ph3.abs() / f;
                                let x3_1 = x3 - 1.0;
                                let aa_up_1 = 2.0 - x3 * x3;
                                let aa_up_2 = x3_1 * x3_1;
                                let y_pulse = ph2_sign + pulse_aa_2 - aa_up_1;
                                pulse_aa_2 = -aa_up_2;
                                osc_a_pulse = st.mixer_osc_a * y_pulse;
                            } else {
                                let y_pulse = ph2_sign + pulse_aa_2;
                                pulse_aa_2 = 0.0;
                                osc_a_pulse = st.mixer_osc_a * y_pulse;
                            }
                            vo.osc_a_pulse_aa2 = pulse_aa_2;
                        }
                    }
                }
                vo.osc_a_phase = ph;
            }

            // EQ: lift highs (up to +3.1 dB at Nyquist) lost to the anti-aliasing.
            let eq_in = osc_a_pulse + osc_a_saw + st.mixer_osc_b * (osc_b_saw - osc_b_pulse_tri);
            let eq_out = eq_in - 0.171 * vo.eq_last;
            vo.eq_last = eq_in;

            let mixer = eq_out + st.mixer_noise * noise_white;

            if filter_version == 0 {
                // Original Pro-53 filter: 2-pole SVF into a notch/2-pole stage, with saturating feedback.
                vo.filter_f_smooth += vo.filter_f_inc;
                let fm = st.filter_pm * poly_mod * vo.filter_f_smooth;
                let mut fnn = (vo.filter_f_smooth + fm) * tau_filter;
                let mut ff = fnn;
                if ff < 0.0 {
                    fnn = 0.0;
                    ff = 0.0;
                } else if ff > st.filter_n_fmax {
                    fnn = st.filter_n_fmax;
                    if ff > st.filter_fmax {
                        ff = st.filter_fmax;
                    }
                }
                let input = mixer + 2.0e-5 * noise_white - vo.saturator_out;
                let mut hpf = input - (vo.filter_bpf * st.filter_d + vo.filter_lpf);
                vo.filter_bpf += hpf * ff;
                vo.filter_lpf += vo.filter_bpf * ff + 1.0e-7;
                let sat_in;
                if st.filter_hpf {
                    let notch = hpf - vo.filter_n_bpf;
                    hpf = notch * st.filter_n_d - vo.filter_n_lpf;
                    vo.filter_n_bpf += hpf * fnn;
                    vo.filter_n_lpf += vo.filter_n_bpf * fnn;
                    sat_in = hpf;
                } else {
                    let notch = vo.filter_lpf - vo.filter_n_bpf;
                    hpf = notch * st.filter_n_d - vo.filter_n_lpf;
                    vo.filter_n_bpf += hpf * fnn;
                    vo.filter_n_lpf += vo.filter_n_bpf * fnn;
                    sat_in = vo.filter_n_lpf;
                }
                vo.saturator_out = if sat_in > 0.0 {
                    if sat_in < 4.0 {
                        sat_in * (sat_in * (-0.125 * 0.13335) + 0.13335)
                    } else {
                        0.13335 * 2.0
                    }
                } else if sat_in > -4.0 {
                    sat_in * (sat_in * (0.125 * 0.13335) + 0.13335)
                } else {
                    -0.13335 * 2.0
                };
                let filter1_hpf = sat_in - vo.filter1_hp_lpf;
                vo.filter1_hp_lpf += filter1_hpf * st.filter1_hpf;
                voice_output -= filter1_hpf * vo.env_a_out * (1.0 + vo.mpe_pressure * 0.35);
            } else {
                let b_aa = filter_version == 2;
                vo.filter_f_smooth += vo.filter_f_inc;
                let fm = st.filter_pm * poly_mod * vo.filter_f_smooth;
                let ff = (vo.filter_f_smooth + fm).max(1.0);
                let g = fasttanf((ff * pi_over_sr).min(1.5));
                let norm = 1.0 / (1.0 + g);
                let gnorm = g * norm;
                let gnorm2 = gnorm * gnorm;
                let gf = gnorm2 * gnorm2;
                let big_g = gf * st.filter_k;
                let scale = 2.0 / 3.0;
                let mut x = (mixer + 2.0e-5 * noise_white) * scale;
                x *= 1.0 + st.filter_k * 0.1;
                let mut s = [0.0_f32; 5];
                if b_aa {
                    let x_prev = vo.filter_x;
                    vo.filter_x = x;
                    x = (x + x_prev) * 0.5;
                    let g2 = g + g;
                    let g2norm = g2 * norm;
                    let mut ss = vo.filter_s[0] - g2norm * vo.filter_s[0];
                    ss = ((ss + vo.filter_xn[0]) * g + vo.filter_s[1]) * norm;
                    ss = ((ss + vo.filter_xn[1]) * g + vo.filter_s[2]) * norm;
                    ss = ((ss + vo.filter_xn[2]) * g + vo.filter_s[3]) * norm;
                    ss = (gf * (x + x) + ss - big_g * vo.filter_xn[3]) / (1.0 + big_g);
                    ss = tanhaa(ss, &mut vo.filter_xn[3], &mut vo.filter_f0[3]);
                    x -= ss * st.filter_k;
                    s[0] = x;
                    let u = (x - vo.filter_s[0]) * g2norm;
                    vo.filter_s[0] += u;
                    x = vo.filter_s[0];
                    s[1] = x;
                    for k in 1..4 {
                        let arg = (x - vo.filter_s[k] - vo.filter_xn[k - 1] * g) * norm;
                        let u = tanhaa(arg, &mut vo.filter_xn[k - 1], &mut vo.filter_f0[k - 1]) * g2;
                        vo.filter_s[k] += u;
                        x = vo.filter_s[k];
                        s[k + 1] = x;
                    }
                } else {
                    let mut ss = gnorm * (0.0 - vo.filter_s[0]) + vo.filter_s[0];
                    ss = gnorm * (ss - vo.filter_s[1]) + vo.filter_s[1];
                    ss = gnorm * (ss - vo.filter_s[2]) + vo.filter_s[2];
                    ss = gnorm * (ss - vo.filter_s[3]) + vo.filter_s[3];
                    ss = fasttanhf(ss) * st.filter_k;
                    x = (x - ss) / (1.0 + big_g);
                    s[0] = x;
                    for k in 0..4 {
                        let u = fasttanhf(x - vo.filter_s[k]) * gnorm;
                        x = vo.filter_s[k] + u;
                        vo.filter_s[k] = u + x;
                        s[k + 1] = x;
                    }
                }
                if st.filter_hpf {
                    x = s[2] - 2.0 * s[3] + s[4];
                }
                x *= 2.0 / scale;
                voice_output += x * vo.env_a_out * (1.0 + vo.mpe_pressure * 0.35);
            }
        }

        // ---- Mono: smoothers and delay ----------------------------------------------------
        if self.st.smoother_count > 0 {
            self.st.smoother_count -= 1;
            self.st.volume_smooth += self.st.volume_inc;
            self.st.delay_wet_smooth += self.st.delay_wet_inc;
            self.st.delay_dry_smooth += self.st.delay_dry_inc;
            self.st.delay_feedback_smooth += self.st.delay_feedback_inc;
        }

        let dry_out = voice_output * self.st.delay_dry_smooth;
        let mut delay_l = 0.0;
        let mut delay_r = 0.0;
        if self.st.delay_active {
            {
                let st = &mut self.st;
                let mut hpf = (voice_output + st.delay_sum * st.delay_feedback_smooth) - st.delay_hpf_lpf;
                st.delay_hpf_lpf += hpf * st.delay_hpf_f + 1e-12;
                hpf -= st.delay_lpf_lpf;
                st.delay_lpf_lpf += hpf * st.delay_lpf_f;
                for k in 0..4 {
                    st.delay_time_mod[k] += st.delay_time_inc[k];
                }
            }
            let inp = self.st.delay_buffer_in;
            self.delay_buffer[inp as usize] = self.st.delay_lpf_lpf;
            let mut taps = [0.0_f32; 4];
            for k in 0..4 {
                let prec = self.st.delay_time_mod[k].max(0.0);
                let trunc = prec as i32;
                let lo = self.delay_buffer[((inp - trunc) & DELAY_MASK) as usize];
                let hi = self.delay_buffer[((inp - trunc - 1) & DELAY_MASK) as usize];
                taps[k] = lo + (prec - trunc as f32) * (hi - lo);
            }
            self.st.delay_buffer_in = (inp + 1) & DELAY_MASK;
            self.st.delay_sum = taps[0] + taps[1] + taps[2] + taps[3];
            delay_l = self.st.delay_wet_smooth * (0.75 * taps[0] + 0.25 * taps[1] + taps[2]);
            delay_r = self.st.delay_wet_smooth * (0.25 * taps[0] + 0.75 * taps[1] + taps[3]);
        }

        (
            self.st.volume_smooth * (dry_out + delay_l),
            self.st.volume_smooth * (dry_out + delay_r),
        )
    }
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    // Transparent below ~0.8, smooth ceiling at 1.0 so stacked chords can't hard-clip.
    let a = x.abs();
    if a <= 0.8 {
        x
    } else {
        let over = (a - 0.8) / 0.2;
        x.signum() * (0.8 + 0.2 * over.tanh())
    }
}

impl SympInstrument for SympPoly5ProEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.poly5"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Poly-5"
    }
    fn category(&self) -> &'static str {
        "Analog Poly"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &POLY5_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = POLY5_PARAM_SPECS.get(id as usize) else { return };
        let v = spec.clamp(value);
        self.params[id as usize] = v;
        self.apply_param(id, v);
    }
    fn preset_count(&self) -> usize {
        POLY5_BANK_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(POLY5_BANK_COUNT - 1);
        PresetMeta { index: i, name: POLY5_BANK[i].name, category: POLY5_BANK[i].category, author: "Pro-54 (GPL)" }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(POLY5_BANK_COUNT - 1);
        self.current_preset = i;
        self.load_patch(&POLY5_BANK[i].values);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        let host_sr = sr.max(8000.0);
        if (host_sr - self.host_sr).abs() < 1e-3 {
            return;
        }
        self.host_sr = host_sr;
        let internal_sr = host_sr * 2.0;
        self.sr = internal_sr;
        self.tau = 1.0 / internal_sr;
        self.tau_filter = 6.283 / internal_sr;
        self.pi_over_sr = core::f32::consts::PI / internal_sr;
        self.decim_l.reset();
        self.decim_r.reset();
        self.update_all_tau_dependent();
        self.reapply_all();
    }
    fn reset(&mut self) {
        let vals = self.params;
        self.init();
        self.load_patch(&vals);
    }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        self.render(events, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chord() -> [SympEvent; 4] {
        [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 57, velocity: 0.8 } },
            SympEvent { sample_offset: 10, kind: SympEventKind::NoteOn { note: 64, velocity: 0.8 } },
            SympEvent { sample_offset: 20, kind: SympEventKind::NoteOn { note: 69, velocity: 0.8 } },
            SympEvent { sample_offset: 30000, kind: SympEventKind::NoteOff { note: 57 } },
        ]
    }

    #[test]
    fn every_factory_patch_is_finite_bounded_and_audible() {
        let mut eng = SympPoly5ProEngine::new(48_000.0);
        let mut l = vec![0.0_f32; 48_000];
        let mut r = vec![0.0_f32; 48_000];
        let mut silent = 0;
        for i in 0..POLY5_BANK_COUNT {
            eng.reset();
            eng.load_preset(i);
            eng.process(&chord(), &mut l, &mut r);
            let mut peak = 0.0_f32;
            for (&a, &b) in l.iter().zip(r.iter()) {
                assert!(a.is_finite() && b.is_finite(), "patch {i} ({}) produced NaN", POLY5_BANK[i].name);
                peak = peak.max(a.abs()).max(b.abs());
            }
            assert!(peak <= 1.0, "patch {i} peak {peak}");
            if peak < 1e-3 {
                silent += 1;
            }
        }
        // A few patches rely on the mod wheel or are percussive noise; nearly all must speak.
        assert!(silent < POLY5_BANK_COUNT / 20, "{silent} silent patches");
    }

    #[test]
    fn ladder_filter_versions_and_high_sample_rate_stay_clean() {
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        for sr in [44_100.0, 96_000.0] {
            let mut eng = SympPoly5ProEngine::new(sr);
            for version in [1.0, 2.0] {
                for i in (0..POLY5_BANK_COUNT).step_by(17) {
                    eng.load_preset(i);
                    eng.set_param(p::FILTER_VERSION, version);
                    eng.set_param(p::FILTER_RES, 100.0);
                    eng.process(&chord(), &mut l, &mut r);
                    let peak = l.iter().chain(r.iter()).fold(0.0_f32, |a, &b| {
                        assert!(b.is_finite());
                        a.max(b.abs())
                    });
                    assert!(peak <= 1.0);
                    eng.reset();
                }
            }
        }
    }

    #[test]
    fn voice_stealing_cycles_five_voices() {
        let mut eng = SympPoly5ProEngine::new(44_100.0);
        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        for n in 0..40u8 {
            let ev = [
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 40 + n, velocity: 0.7 } },
                SympEvent { sample_offset: 100, kind: SympEventKind::NoteOff { note: 40 + ((u16::from(n) * 7) % 30) as u8 } },
            ];
            eng.process(&ev, &mut l, &mut r);
        }
        assert!(l.iter().all(|x| x.is_finite()));
    }

    fn estimate_fundamental_hz(samples: &[f32], sample_rate: f32) -> f32 {
        let start = samples.len() / 4;
        let mut crossings = 0usize;
        let mut first_idx = None;
        let mut last_idx = 0usize;
        for i in (start + 1)..samples.len() {
            if samples[i - 1] <= 0.0 && samples[i] > 0.0 {
                if first_idx.is_none() {
                    first_idx = Some(i);
                } else {
                    crossings += 1;
                }
                last_idx = i;
            }
        }
        let first = first_idx.expect("expected zero crossings in steady-state signal");
        assert!(crossings >= 4, "expected at least 4 cycles, got {crossings}");
        let avg_period = (last_idx - first) as f32 / crossings as f32;
        sample_rate / avg_period
    }

    #[test]
    fn poly5_pro_scl_microtuning_shifts_pitch_accurately_zero_alloc() {
        let sr = 48_000.0_f32;
        let scl_ji = "\
! 5-limit JI
5-limit Just Intonation
 7
 9/8
 5/4
 4/3
 3/2
 5/3
 15/8
 2/1
";
        let ji_table = TuningTable::from_scl(scl_ji, 60, 261.62558).unwrap();

        let render_note_hz = |tuning: Option<TuningTable>| -> f32 {
            let mut eng = Box::new(SympPoly5ProEngine::new(sr));
            eng.load_preset(0);
            eng.set_param(p::ANALOG, 0.0);
            eng.set_param(p::UNISON, 0.0);
            eng.set_param(p::GLIDE, 0.0);
            eng.set_param(p::MASTER_TUNE, 50.0);
            eng.set_param(p::OSC_A_FREQ, 50.0);
            eng.set_param(p::OSC_A_SAW, 1.0);
            eng.set_param(p::OSC_A_PULSE, 0.0);
            eng.set_param(p::OSC_A_SYNC, 0.0);
            eng.set_param(p::MIX_OSC_A, 100.0);
            eng.set_param(p::MIX_OSC_B, 0.0);
            eng.set_param(p::MIX_NOISE, 0.0);
            eng.set_param(p::POLYMOD_FREQ_A, 0.0);
            eng.set_param(p::POLYMOD_PW_A, 0.0);
            eng.set_param(p::POLYMOD_FILT, 0.0);
            eng.set_param(p::POLYMOD_FILTER_ENV, 50.0);
            eng.set_param(p::POLYMOD_OSC_B, 50.0);
            eng.set_param(p::FILTER_VERSION, 1.0);
            eng.set_param(p::FILTER_HPF, 0.0);
            eng.set_param(p::FILTER_CUTOFF, 55.0);
            eng.set_param(p::FILTER_RES, 0.0);
            eng.set_param(p::FILTER_ENV_AMT, 50.0);
            eng.set_param(p::FILTER_KEYBOARD, 0.0);
            eng.set_param(p::AMP_ATTACK, 0.0);
            eng.set_param(p::AMP_SUSTAIN, 100.0);
            eng.set_param(p::DELAY_ON, 0.0);
            eng.set_param(p::MOD_WHEEL, 0.0);
            eng.reset();
            if let Some(t) = tuning {
                eng.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            crate::tests::assert_zero_allocs("poly5_pro_scl", || {
                eng.process(&ev, &mut l, &mut r);
            });
            estimate_fundamental_hz(&l, sr)
        };

        let hz_12tet = render_note_hz(None);
        let hz_ji = render_note_hz(Some(ji_table));

        // 12-TET MIDI 61 = 277.18 Hz; 5-limit JI degree 1 (9/8 above C4) = 294.33 Hz
        assert!(
            (hz_12tet - 277.18).abs() < 3.0,
            "expected ~277.18 Hz in 12-TET, got {hz_12tet:.2} Hz"
        );
        assert!(
            (hz_ji - 294.33).abs() < 3.0,
            "expected ~294.33 Hz in 5-limit JI (9/8), got {hz_ji:.2} Hz"
        );
    }

    #[test]
    fn poly5_pro_mpe_per_note_expression_isolation_zero_alloc() {
        let sr = 48_000.0_f32;
        let setup = |eng: &mut SympPoly5ProEngine| {
            eng.load_preset(0);
            eng.set_param(p::ANALOG, 0.0);
            eng.set_param(p::UNISON, 0.0);
            eng.set_param(p::FILTER_CUTOFF, 45.0);
            eng.set_param(p::FILTER_ENV_AMT, 50.0);
            eng.set_param(p::DELAY_ON, 0.0);
            eng.set_param(p::MOD_WHEEL, 0.0);
            eng.reset();
        };

        // 1. Voice-level isolation + zero-alloc check
        let mut eng = Box::new(SympPoly5ProEngine::new(sr));
        setup(&mut eng);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("poly5_pro_mpe", || {
            eng.process(&events, &mut l, &mut r);
        });

        let v60 = (0..eng.active_voices as usize)
            .find(|&v| eng.voices[v].is_active && eng.coll_note[v] == 60)
            .unwrap();
        let v67 = (0..eng.active_voices as usize)
            .find(|&v| eng.voices[v].is_active && eng.coll_note[v] == 67)
            .unwrap();
        assert_eq!(eng.voices[v60].mpe_pitch_offset, 0.0);
        assert_eq!(eng.voices[v60].mpe_timbre, 0.0);
        assert_eq!(eng.voices[v60].mpe_pressure, 0.0);
        assert!((eng.voices[v67].mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((eng.voices[v67].mpe_timbre - 0.75).abs() < 1e-6);
        assert!((eng.voices[v67].mpe_pressure - 0.6).abs() < 1e-6);

        // 2. Audio-level isolation
        let mut eng_base = Box::new(SympPoly5ProEngine::new(sr));
        let mut eng_other = Box::new(SympPoly5ProEngine::new(sr));
        let mut eng_target = Box::new(SympPoly5ProEngine::new(sr));
        setup(&mut eng_base);
        setup(&mut eng_other);
        setup(&mut eng_target);

        let mut lb = vec![0.0_f32; 2048];
        let mut rb = vec![0.0_f32; 2048];
        let mut lo = vec![0.0_f32; 2048];
        let mut ro = vec![0.0_f32; 2048];
        let mut lt = vec![0.0_f32; 2048];
        let mut rt = vec![0.0_f32; 2048];

        eng_base.process(
            &[SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } }],
            &mut lb,
            &mut rb,
        );
        eng_other.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 67, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.9 } },
            ],
            &mut lo,
            &mut ro,
        );
        eng_target.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 60, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 60, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 60, pressure: 0.9 } },
            ],
            &mut lt,
            &mut rt,
        );

        assert_eq!(lb, lo, "MPE targeting note 67 must not affect note 60 audio");
        let max_diff = lb
            .iter()
            .zip(lt.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_diff > 0.05,
            "MPE targeting note 60 must audibly change output (max_diff={max_diff})"
        );
    }
}
