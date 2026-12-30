// SPDX-License-Identifier: GPL-3.0-only
//! Real-time sound amplification, 3-band equalizer, dialogue range compression and
//! surround downmix for Qupid's in-play scrub bar. Adapted from brootlite's projector
//! audio DSP so quiet 5.1/7.1 rips can be boosted up to 300% (Kodi's 200% projector
//! lift) without clipping `i16` samples, with zero external math crates in `#![no_std]`.
//!
//! Signal chain per stereo frame (`48_000` Hz default, `8_000..=192_000` Hz supported):
//! 1. Optional `5.1` / `7.1` -> stereo downmix with `+3.2 dB` centre-channel (`FC`) lift
//!    and `LFE` sub-rumble trim (`0.22x`).
//! 2. 3-band RBJ Direct-Form II Transposed biquad cascade:
//!    - Bass low-shelf at `100 Hz` (`S = 1`, `-8..=+8 dB`)
//!    - Voice dialogue peaking filter at `1800 Hz` (`Q = 0.85`, `-8..=+8 dB`)
//!    - Treble high-shelf at `7500 Hz` (`S = 1`, `-8..=+8 dB`)
//! 3. Optional upward/downward envelope Dialogue DRC with a `-54 dBFS` noise gate.
//! 4. Click-free per-frame linear gain ramp (`50%..=300%`) into a smooth Padé `tanh`
//!    soft-knee peak limiter above `0.84` full-scale (`[-32767, 32767]`).
//!
//! At `100%` Flat with DRC off, [`AudioDsp::process_stereo_frames`] takes a zero-work
//! bit-exact fast path once any gain transition has settled.

use alloc::format;
use alloc::string::String;

/// Default SexOS sound ring sample rate (`sex_app::sound::RATE`).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Minimum volume setting (`50%`).
pub const MIN_BOOST_PERCENT: u16 = 50;
/// Maximum volume amplification (`300%`, `+9.5 dB`).
pub const MAX_BOOST_PERCENT: u16 = 300;
/// Minimum per-band EQ cut in dB.
pub const MIN_BAND_DB: i8 = -8;
/// Maximum per-band EQ boost in dB.
pub const MAX_BAND_DB: i8 = 8;

const PI: f32 = core::f32::consts::PI;
const HALF_PI: f32 = core::f32::consts::FRAC_PI_2;
const INV_I16: f32 = 1.0 / 32768.0;
const I16_MAX_F32: f32 = 32767.0;
const NORM_TO_I16: f32 = I16_MAX_F32 * INV_I16;

const LIMITER_KNEE: f32 = 0.84;
const LIMITER_HEADROOM: f32 = 1.0 - LIMITER_KNEE;
const INV_LIMITER_HEADROOM: f32 = 1.0 / LIMITER_HEADROOM;
const LIMITER_KNEE_I16: f32 = LIMITER_KNEE * I16_MAX_F32;
const LIMITER_HEADROOM_I16: f32 = LIMITER_HEADROOM * I16_MAX_F32;
const INV_LIMITER_HEADROOM_I16: f32 = 1.0 / LIMITER_HEADROOM_I16;

// Dialogue DRC constants.
const DRC_GATE: f32 = 0.0020;
const DRC_GATE_INV_WIDTH: f32 = 1.0 / 0.018;
const DRC_LIFT_TOP: f32 = 0.12;
const DRC_LIFT_SLOPE: f32 = 1.10 / 0.12;
const DRC_COMP_THRESH: f32 = 0.50;
// `(0.50 + (env - 0.50) * 0.45) / env == 0.45 + 0.275 / env`.
const DRC_COMP_BASE: f32 = 0.45;
const DRC_COMP_NUM: f32 = 0.275;

// Pre-scaled 5.1 / 7.1 surround downmix constants (`FC` lifted `+3.2 dB`: `1.02` vs `0.7071`).
// Keeping the exact `f32` per-channel weights and folding `INV_I16 * I16_MAX_F32` into the
// final normalize scale removes 6–8 multiplies/frame while matching `origin/master` mantissas
// (since `INV_I16 = 2^-15` is exponent-only in IEEE-754).
const SCALE_51_I16: f32 = 0.54 * NORM_TO_I16;
const SCALE_71_I16: f32 = 0.50 * NORM_TO_I16;

/// `10^(dB / 40)` for integer `dB` in `-12..=12` (index `(db + 12) as usize`).
const DB_QUARTER_AMP: [f32; 25] = [
    0.50118723, 0.53088444, 0.56234133, 0.59566214, 0.63095734,
    0.66834392, 0.70794578, 0.74989421, 0.79432823, 0.84139514,
    0.89125094, 0.94406088, 1.00000000, 1.05925373, 1.12201845,
    1.18850223, 1.25892541, 1.33352143, 1.41253754, 1.49623566,
    1.58489319, 1.67880402, 1.77827941, 1.88364909, 1.99526231,
];

/// Named equalizer and dynamics curves in the in-play scrub bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqPreset {
    Flat,
    Projector,
    Dialogue,
    Cinema,
    Night,
    Custom,
}

impl EqPreset {
    pub const CYCLE_ORDER: [EqPreset; 5] = [
        EqPreset::Flat,
        EqPreset::Projector,
        EqPreset::Dialogue,
        EqPreset::Cinema,
        EqPreset::Night,
    ];

    pub fn id(self) -> &'static str {
        match self {
            EqPreset::Flat => "flat",
            EqPreset::Projector => "projector",
            EqPreset::Dialogue => "dialogue",
            EqPreset::Cinema => "cinema",
            EqPreset::Night => "night",
            EqPreset::Custom => "custom",
        }
    }

    pub fn from_id(id: &str) -> EqPreset {
        if id.eq_ignore_ascii_case("projector") { EqPreset::Projector }
        else if id.eq_ignore_ascii_case("dialogue") { EqPreset::Dialogue }
        else if id.eq_ignore_ascii_case("cinema") { EqPreset::Cinema }
        else if id.eq_ignore_ascii_case("night") { EqPreset::Night }
        else if id.eq_ignore_ascii_case("custom") { EqPreset::Custom }
        else { EqPreset::Flat }
    }

    pub fn label(self) -> &'static str {
        match self {
            EqPreset::Flat => "Flat",
            EqPreset::Projector => "Projector",
            EqPreset::Dialogue => "Dialogue",
            EqPreset::Cinema => "Cinema Bass",
            EqPreset::Night => "Night DRC",
            EqPreset::Custom => "Custom",
        }
    }

    /// `(bass_db, voice_db, treble_db, dialogue_drc)` for built-in presets.
    pub fn curve(self) -> (i8, i8, i8, bool) {
        match self {
            EqPreset::Flat => (0, 0, 0, false),
            EqPreset::Projector => (2, 5, 2, true),
            EqPreset::Dialogue => (-2, 6, 2, true),
            EqPreset::Cinema => (5, 2, 2, false),
            EqPreset::Night => (-3, 5, 0, true),
            EqPreset::Custom => (0, 0, 0, false),
        }
    }
}

/// User-facing sound boost, 3-band EQ and dialogue DRC settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioDspConfig {
    /// Volume percentage in `50..=300` (`100` = unity, `200` = `2.0x` projector boost).
    pub boost_percent: u16,
    pub preset: EqPreset,
    /// `100 Hz` low-shelf gain in `-8..=8` dB.
    pub bass_db: i8,
    /// `1.8 kHz` voice peaking gain in `-8..=8` dB.
    pub voice_db: i8,
    /// `7.5 kHz` high-shelf gain in `-8..=8` dB.
    pub treble_db: i8,
    /// Upward whisper lift + loud peak taming for quiet rooms and projectors.
    pub dialogue_drc: bool,
}

impl Default for AudioDspConfig {
    fn default() -> Self {
        Self {
            boost_percent: 100,
            preset: EqPreset::Flat,
            bass_db: 0,
            voice_db: 0,
            treble_db: 0,
            dialogue_drc: false,
        }
    }
}

impl AudioDspConfig {
    pub fn normalized(mut self) -> Self {
        self.boost_percent = self.boost_percent.clamp(MIN_BOOST_PERCENT, MAX_BOOST_PERCENT);
        self.bass_db = self.bass_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self.voice_db = self.voice_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self.treble_db = self.treble_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self
    }

    /// True when the whole chain is bit-exact pass-through (`100%` Flat, DRC off).
    pub fn is_identity(&self) -> bool {
        self.boost_percent == 100
            && self.bass_db == 0
            && self.voice_db == 0
            && self.treble_db == 0
            && !self.dialogue_drc
    }

    pub fn apply_preset(&mut self, preset: EqPreset) {
        self.preset = preset;
        if preset != EqPreset::Custom {
            let (b, v, t, drc) = preset.curve();
            self.bass_db = b;
            self.voice_db = v;
            self.treble_db = t;
            self.dialogue_drc = drc;
        }
    }

    pub fn cycle_preset(&mut self) -> EqPreset {
        let idx = EqPreset::CYCLE_ORDER
            .iter()
            .position(|&p| p == self.preset)
            .map_or(0, |i| (i + 1) % EqPreset::CYCLE_ORDER.len());
        let next = EqPreset::CYCLE_ORDER[idx];
        self.apply_preset(next);
        next
    }

    pub fn step_boost(&mut self, delta_percent: i16) -> u16 {
        let next = (self.boost_percent as i32 + delta_percent as i32)
            .clamp(MIN_BOOST_PERCENT as i32, MAX_BOOST_PERCENT as i32) as u16;
        self.boost_percent = next;
        next
    }

    /// One-press Kodi projector toggle between `100%` and `200%`.
    pub fn toggle_boost_200(&mut self) -> u16 {
        self.boost_percent = if self.boost_percent == 200 { 100 } else { 200 };
        self.boost_percent
    }

    pub fn set_bands(&mut self, bass_db: i8, voice_db: i8, treble_db: i8) {
        self.bass_db = bass_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self.voice_db = voice_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self.treble_db = treble_db.clamp(MIN_BAND_DB, MAX_BAND_DB);
        self.preset = EqPreset::CYCLE_ORDER
            .iter()
            .copied()
            .find(|p| {
                let (b, v, t, drc) = p.curve();
                b == self.bass_db && v == self.voice_db && t == self.treble_db && drc == self.dialogue_drc
            })
            .unwrap_or(EqPreset::Custom);
    }

    /// Compact label for Qupid's scrub-bar button alongside Audio / Subtitles / Next.
    pub fn osd_button_label(&self) -> String {
        if self.is_identity() {
            return String::from("Vol / EQ");
        }
        let eq_active = self.bass_db != 0 || self.voice_db != 0 || self.treble_db != 0 || self.dialogue_drc;
        match (self.boost_percent != 100, eq_active) {
            (true, true) => format!("Vol {}% · {}", self.boost_percent, self.preset.label()),
            (true, false) => format!("Vol {}%", self.boost_percent),
            (false, _) => format!("EQ · {}", self.preset.label()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    bypass: bool,
}

impl BiquadCoeffs {
    #[inline]
    const fn from_df2t(b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> Self {
        Self { b0, b1, b2, a1, a2, bypass: false }
    }
}

impl Default for BiquadCoeffs {
    fn default() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, bypass: true }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BiquadState {
    z1: [f32; 2],
    z2: [f32; 2],
}

impl BiquadState {
    #[inline]
    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }
}

#[derive(Clone, Copy)]
struct ActiveBand {
    slot: u8,
    c: BiquadCoeffs,
    z1: [f32; 2],
    z2: [f32; 2],
}

impl ActiveBand {
    #[inline]
    const fn empty() -> Self {
        Self {
            slot: 0,
            c: BiquadCoeffs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, bypass: true },
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn from_pair(slot: u8, c: BiquadCoeffs, st: BiquadState) -> Self {
        Self { slot, c, z1: st.z1, z2: st.z2 }
    }
}

#[inline(always)]
fn biquad_step(
    x: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: &mut f32,
    z2: &mut f32,
) -> f32 {
    let y = b0 * x + *z1;
    *z1 = b1 * x - a1 * y + *z2;
    *z2 = b2 * x - a2 * y;
    y
}

#[inline(always)]
fn drc_step(env: &mut f32, attack: f32, release: f32, l: f32, r: f32) -> f32 {
    let peak = abs_f32(l).max(abs_f32(r));
    let e = *env;
    let coeff = if peak > e { attack } else { release };
    let e = e + coeff * (peak - e);
    *env = e;
    if e > DRC_COMP_THRESH {
        // Downward taming above -6 dBFS (`0.50`): `(0.50 + (e - 0.50) * 0.45) / e`.
        DRC_COMP_BASE + DRC_COMP_NUM / e
    } else {
        // Branchless -54 dBFS noise gate + upward dialogue lift + 0.12..=0.50 deadzone.
        let gate_ramp = ((e - DRC_GATE) * DRC_GATE_INV_WIDTH).max(0.0).min(1.0);
        let lift_delta = (DRC_LIFT_TOP - e).max(0.0) * DRC_LIFT_SLOPE;
        1.0 + gate_ramp * lift_delta
    }
}

#[inline(always)]
fn round_f32_to_i16_unclamped(scaled: f32) -> i16 {
    // IEEE-754 branchless round-half-away-from-zero: copy sign of `scaled` onto `0.5`.
    let half = f32::from_bits(0x3f00_0000 | (scaled.to_bits() & 0x8000_0000));
    (scaled + half) as i32 as i16
}

/// Branchless NaN-safe Padé `tanh` soft limiter directly in output `i16` scale.
/// Used in data-parallel loops (`gain >= 0.84` fallback, 5.1/7.1 downmix) so LLVM auto-vectorizes.
#[inline(always)]
fn soft_limit_i16_simd(x_i16: f32) -> i16 {
    let ax = if x_i16.is_nan() { 0.0 } else { abs_f32(x_i16) };
    let u = ((ax - LIMITER_KNEE_I16) * INV_LIMITER_HEADROOM_I16).max(0.0).min(3.0);
    let u2 = u * u;
    let shaped = (u * (27.0 + u2)) / (27.0 + 9.0 * u2);
    let mag_i16 = ax.min(LIMITER_KNEE_I16) + LIMITER_HEADROOM_I16 * shaped;
    let sign = x_i16.to_bits() & 0x8000_0000;
    let signed = f32::from_bits(mag_i16.to_bits() | sign);
    let half = f32::from_bits(0x3f00_0000 | sign);
    (signed + half) as i32 as i16
}

/// Fast-path Padé `tanh` soft limiter for scalar loop-carried paths (EQ / DRC):
/// skips the Padé division completely whenever `|x| <= 0.84` full-scale.
#[inline(always)]
fn soft_limit_i16_scalar(x_i16: f32) -> i16 {
    let ax = abs_f32(x_i16);
    if ax <= LIMITER_KNEE_I16 {
        // NaN fails `<=`; |x_i16| <= 27524.28 fits in i16 without clamp.
        return round_f32_to_i16_unclamped(x_i16);
    }
    soft_limit_i16_over_knee(x_i16, ax)
}

#[inline]
fn soft_limit_i16_over_knee(x_i16: f32, ax_i16: f32) -> i16 {
    if ax_i16.is_nan() {
        return 0;
    }
    let u = (ax_i16 - LIMITER_KNEE_I16) * INV_LIMITER_HEADROOM_I16;
    let mag_i16 = if u >= 3.0 {
        I16_MAX_F32
    } else {
        let u2 = u * u;
        let shaped = (u * (27.0 + u2)) / (27.0 + 9.0 * u2);
        LIMITER_KNEE_I16 + LIMITER_HEADROOM_I16 * shaped
    };
    let rounded = ((mag_i16 + 0.5) as i32).min(32767);
    if (x_i16.to_bits() & 0x8000_0000) != 0 {
        (-rounded) as i16
    } else {
        rounded as i16
    }
}

/// Stateful `#![no_std]` stereo audio processor and surround downmixer.
#[derive(Clone, Debug)]
pub struct AudioDsp {
    sample_rate: u32,
    cfg: AudioDspConfig,
    target_gain: f32,
    current_gain: f32,
    bass: BiquadCoeffs,
    voice: BiquadCoeffs,
    treble: BiquadCoeffs,
    bass_state: BiquadState,
    voice_state: BiquadState,
    treble_state: BiquadState,
    env: f32,
    drc_attack: f32,
    drc_release: f32,
}

impl Default for AudioDsp {
    fn default() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE, AudioDspConfig::default())
    }
}

impl AudioDsp {
    pub fn new(sample_rate: u32, config: AudioDspConfig) -> Self {
        let sr = sample_rate.clamp(8_000, 192_000);
        let cfg = config.normalized();
        let gain = cfg.boost_percent as f32 * 0.01;
        let mut dsp = Self {
            sample_rate: sr,
            cfg,
            target_gain: gain,
            current_gain: gain,
            bass: BiquadCoeffs::default(),
            voice: BiquadCoeffs::default(),
            treble: BiquadCoeffs::default(),
            bass_state: BiquadState::default(),
            voice_state: BiquadState::default(),
            treble_state: BiquadState::default(),
            env: 0.0,
            drc_attack: one_pole_coeff(sr, 0.012),
            drc_release: one_pole_coeff(sr, 0.180),
        };
        dsp.rebuild_filters();
        dsp
    }

    pub fn config(&self) -> AudioDspConfig {
        self.cfg
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.clamp(8_000, 192_000);
        if sr != self.sample_rate {
            self.sample_rate = sr;
            self.drc_attack = one_pole_coeff(sr, 0.012);
            self.drc_release = one_pole_coeff(sr, 0.180);
            self.reset_state();
            self.rebuild_filters();
        }
    }

    pub fn set_config(&mut self, config: AudioDspConfig) {
        let next = config.normalized();
        let filters_changed = next.bass_db != self.cfg.bass_db
            || next.voice_db != self.cfg.voice_db
            || next.treble_db != self.cfg.treble_db;
        // A band at 0 dB is bypassed and its delay line stops; one switched on again
        // starts from silence instead of replaying old samples.
        if (next.bass_db == 0) != (self.cfg.bass_db == 0) { self.bass_state.reset(); }
        if (next.voice_db == 0) != (self.cfg.voice_db == 0) { self.voice_state.reset(); }
        if (next.treble_db == 0) != (self.cfg.treble_db == 0) { self.treble_state.reset(); }
        self.cfg = next;
        self.target_gain = next.boost_percent as f32 * 0.01;
        if filters_changed {
            self.rebuild_filters();
        }
    }

    /// Clears filter delay lines and DRC envelope on seek or track switch.
    pub fn reset_state(&mut self) {
        self.bass_state.reset();
        self.voice_state.reset();
        self.treble_state.reset();
        self.env = 0.0;
        self.current_gain = self.target_gain;
    }

    fn rebuild_filters(&mut self) {
        let fs = self.sample_rate as f32;
        self.bass = design_low_shelf(fs, 100.0, self.cfg.bass_db);
        self.voice = design_peaking(fs, 1800.0, 0.85, self.cfg.voice_db);
        self.treble = design_high_shelf(fs, 7500.0, self.cfg.treble_db);
    }

    /// Processes `[[i16; 2]]` stereo PCM frames in-place (`sex_media` native layout).
    pub fn process_stereo_frames(&mut self, frames: &mut [[i16; 2]]) {
        if frames.is_empty() {
            return;
        }
        if self.cfg.is_identity() && abs_f32(self.current_gain - 1.0) < 1e-5 {
            self.current_gain = 1.0;
            return;
        }

        let gain_step = (self.target_gain - self.current_gain) / (frames.len() as f32);
        let ramped = self.current_gain != self.target_gain;
        let drc_active = self.cfg.dialogue_drc;
        let (mut active, n_active) = self.pack_active_bands();

        let gain_i16 = self.current_gain * I16_MAX_F32;
        let step_i16 = gain_step * I16_MAX_F32;
        let mut env = self.env;
        let attack = self.drc_attack;
        let release = self.drc_release;

        match (n_active, drc_active, ramped) {
            (0, false, false) => process_stereo_gain_only_settled(frames, self.current_gain),
            (0, false, true) => {
                process_stereo_gain_only_ramped(frames, self.current_gain * NORM_TO_I16, gain_step * NORM_TO_I16);
            }
            (0, true, false) => {
                process_stereo_drc_only::<false>(frames, gain_i16, 0.0, &mut env, attack, release);
            }
            (0, true, true) => {
                process_stereo_drc_only::<true>(frames, gain_i16, step_i16, &mut env, attack, release);
            }
            (1, false, false) => {
                process_stereo_eq1::<false, false>(frames, &mut active[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (1, false, true) => {
                process_stereo_eq1::<false, true>(frames, &mut active[0], gain_i16, step_i16, &mut env, attack, release);
            }
            (1, true, false) => {
                process_stereo_eq1::<true, false>(frames, &mut active[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (1, true, true) => {
                process_stereo_eq1::<true, true>(frames, &mut active[0], gain_i16, step_i16, &mut env, attack, release);
            }
            (2, false, false) => {
                let (first, rest) = active.split_at_mut(1);
                process_stereo_eq2::<false, false>(frames, &mut first[0], &mut rest[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (2, false, true) => {
                let (first, rest) = active.split_at_mut(1);
                process_stereo_eq2::<false, true>(frames, &mut first[0], &mut rest[0], gain_i16, step_i16, &mut env, attack, release);
            }
            (2, true, false) => {
                let (first, rest) = active.split_at_mut(1);
                process_stereo_eq2::<true, false>(frames, &mut first[0], &mut rest[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (2, true, true) => {
                let (first, rest) = active.split_at_mut(1);
                process_stereo_eq2::<true, true>(frames, &mut first[0], &mut rest[0], gain_i16, step_i16, &mut env, attack, release);
            }
            (_, false, false) => {
                let (a, bc) = active.split_at_mut(1);
                let (b, c) = bc.split_at_mut(1);
                process_stereo_eq3::<false, false>(frames, &mut a[0], &mut b[0], &mut c[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (_, false, true) => {
                let (a, bc) = active.split_at_mut(1);
                let (b, c) = bc.split_at_mut(1);
                process_stereo_eq3::<false, true>(frames, &mut a[0], &mut b[0], &mut c[0], gain_i16, step_i16, &mut env, attack, release);
            }
            (_, true, false) => {
                let (a, bc) = active.split_at_mut(1);
                let (b, c) = bc.split_at_mut(1);
                process_stereo_eq3::<true, false>(frames, &mut a[0], &mut b[0], &mut c[0], gain_i16, 0.0, &mut env, attack, release);
            }
            (_, true, true) => {
                let (a, bc) = active.split_at_mut(1);
                let (b, c) = bc.split_at_mut(1);
                process_stereo_eq3::<true, true>(frames, &mut a[0], &mut b[0], &mut c[0], gain_i16, step_i16, &mut env, attack, release);
            }
        }

        self.store_active_bands(&active[..n_active]);
        self.env = env;
        self.current_gain = self.target_gain;
    }

    #[inline]
    fn pack_active_bands(&self) -> ([ActiveBand; 3], usize) {
        let mut active = [ActiveBand::empty(); 3];
        let mut n = 0usize;
        if !self.bass.bypass {
            active[n] = ActiveBand::from_pair(0, self.bass, self.bass_state);
            n += 1;
        }
        if !self.voice.bypass {
            active[n] = ActiveBand::from_pair(1, self.voice, self.voice_state);
            n += 1;
        }
        if !self.treble.bypass {
            active[n] = ActiveBand::from_pair(2, self.treble, self.treble_state);
            n += 1;
        }
        (active, n)
    }

    #[inline]
    fn store_active_bands(&mut self, active: &[ActiveBand]) {
        for band in active {
            let st = match band.slot {
                0 => &mut self.bass_state,
                1 => &mut self.voice_state,
                _ => &mut self.treble_state,
            };
            st.z1 = band.z1;
            st.z2 = band.z2;
        }
    }

    /// Processes interleaved mono (`channels == 1`) or stereo (`channels == 2`) `i16` PCM.
    pub fn process_interleaved_i16(&mut self, samples: &mut [i16], channels: usize) {
        if samples.is_empty() || (channels != 1 && channels != 2) {
            return;
        }
        if self.cfg.is_identity() && abs_f32(self.current_gain - 1.0) < 1e-5 {
            self.current_gain = 1.0;
            return;
        }
        let n_frames = samples.len() / channels;
        if n_frames == 0 {
            return;
        }
        let gain_step = (self.target_gain - self.current_gain) / (n_frames as f32);
        let ramped = self.current_gain != self.target_gain;
        let drc_active = self.cfg.dialogue_drc;
        let (mut active, n_active) = self.pack_active_bands();
        let gain_i16 = self.current_gain * I16_MAX_F32;
        let step_i16 = gain_step * I16_MAX_F32;
        let mut env = self.env;
        let attack = self.drc_attack;
        let release = self.drc_release;

        if channels == 2 {
            let mut g_i16 = gain_i16;
            if n_active == 0 && !drc_active {
                let mut scale_i16 = self.current_gain * NORM_TO_I16;
                let s_step = gain_step * NORM_TO_I16;
                if !ramped && self.current_gain < LIMITER_KNEE {
                    for pair in samples.chunks_exact_mut(2) {
                        pair[0] = round_f32_to_i16_unclamped(pair[0] as f32 * scale_i16);
                        pair[1] = round_f32_to_i16_unclamped(pair[1] as f32 * scale_i16);
                    }
                } else {
                    for pair in samples.chunks_exact_mut(2) {
                        if ramped {
                            scale_i16 += s_step;
                        }
                        pair[0] = soft_limit_i16_simd(pair[0] as f32 * scale_i16);
                        pair[1] = soft_limit_i16_simd(pair[1] as f32 * scale_i16);
                    }
                }
            } else {
                for pair in samples.chunks_exact_mut(2) {
                    if ramped {
                        g_i16 += step_i16;
                    }
                    let mut l = pair[0] as f32 * INV_I16;
                    let mut r = pair[1] as f32 * INV_I16;
                    for band in &mut active[..n_active] {
                        l = biquad_step(l, band.c.b0, band.c.b1, band.c.b2, band.c.a1, band.c.a2, &mut band.z1[0], &mut band.z2[0]);
                        r = biquad_step(r, band.c.b0, band.c.b1, band.c.b2, band.c.a1, band.c.a2, &mut band.z1[1], &mut band.z2[1]);
                    }
                    let total = if drc_active {
                        g_i16 * drc_step(&mut env, attack, release, l, r)
                    } else {
                        g_i16
                    };
                    pair[0] = soft_limit_i16_scalar(l * total);
                    pair[1] = soft_limit_i16_scalar(r * total);
                }
            }
        } else {
            let mut g_i16 = gain_i16;
            if n_active == 0 && !drc_active {
                let mut scale_i16 = self.current_gain * NORM_TO_I16;
                let s_step = gain_step * NORM_TO_I16;
                if !ramped && self.current_gain < LIMITER_KNEE {
                    for s in samples.iter_mut() {
                        *s = round_f32_to_i16_unclamped(*s as f32 * scale_i16);
                    }
                } else {
                    for s in samples.iter_mut() {
                        if ramped {
                            scale_i16 += s_step;
                        }
                        *s = soft_limit_i16_simd(*s as f32 * scale_i16);
                    }
                }
            } else {
                for s in samples.iter_mut() {
                    if ramped {
                        g_i16 += step_i16;
                    }
                    let mut x = *s as f32 * INV_I16;
                    for band in &mut active[..n_active] {
                        x = biquad_step(x, band.c.b0, band.c.b1, band.c.b2, band.c.a1, band.c.a2, &mut band.z1[0], &mut band.z2[0]);
                    }
                    let total = if drc_active {
                        g_i16 * drc_step(&mut env, attack, release, x, x)
                    } else {
                        g_i16
                    };
                    *s = soft_limit_i16_scalar(x * total);
                }
            }
        }
        self.store_active_bands(&active[..n_active]);
        self.env = env;
        self.current_gain = self.target_gain;
    }

    /// Downmixes interleaved `5.1` (`6` ch: `FL, FR, FC, LFE, BL, BR`) or `7.1` (`8` ch:
    /// `FL, FR, FC, LFE, BL, BR, SL, SR`) `i16` PCM into stereo frames with a `+3.2 dB`
    /// centre-channel dialogue lift (`FC * 1.02` vs standard `0.707`) and `LFE` trim,
    /// then applies the configured EQ, DRC, volume boost and soft-knee limiter.
    /// Returns the number of stereo frames written to `out_frames`.
    pub fn downmix_surround_to_stereo(
        &mut self,
        interleaved_src: &[i16],
        channels: usize,
        out_frames: &mut [[i16; 2]],
    ) -> usize {
        if channels == 0 {
            return 0;
        }
        let count = (interleaved_src.len() / channels).min(out_frames.len());
        let out = &mut out_frames[..count];
        match channels {
            1 => {
                for (&m, dst) in interleaved_src[..count].iter().zip(out.iter_mut()) {
                    *dst = [m, m];
                }
            }
            2 => {
                for (src, dst) in interleaved_src.chunks_exact(2).zip(out.iter_mut()) {
                    *dst = [src[0], src[1]];
                }
            }
            6 => downmix_51_to_stereo(interleaved_src, out),
            8 => downmix_71_to_stereo(interleaved_src, out),
            _ => {
                let r_idx = 1.min(channels - 1);
                for (src, dst) in interleaved_src.chunks_exact(channels).zip(out.iter_mut()) {
                    *dst = [src[0], src[r_idx]];
                }
            }
        }
        self.process_stereo_frames(out);
        count
    }
}

fn downmix_51_to_stereo(src: &[i16], out: &mut [[i16; 2]]) {
    let src = &src[..out.len() * 6];
    for (s, d) in src.chunks_exact(6).zip(out.iter_mut()) {
        let fl = s[0] as f32;
        let fr = s[1] as f32;
        let fc = s[2] as f32;
        let lfe = s[3] as f32;
        let bl = s[4] as f32;
        let br = s[5] as f32;
        let center_lfe = fc * 1.02 + lfe * 0.22;
        let dl = (fl * 0.82 + center_lfe + bl * 0.50) * SCALE_51_I16;
        let dr = (fr * 0.82 + center_lfe + br * 0.50) * SCALE_51_I16;
        *d = [soft_limit_i16_simd(dl), soft_limit_i16_simd(dr)];
    }
}

fn downmix_71_to_stereo(src: &[i16], out: &mut [[i16; 2]]) {
    let src = &src[..out.len() * 8];
    for (s, d) in src.chunks_exact(8).zip(out.iter_mut()) {
        let fl = s[0] as f32;
        let fr = s[1] as f32;
        let fc = s[2] as f32;
        let lfe = s[3] as f32;
        let bl = s[4] as f32;
        let br = s[5] as f32;
        let sl = s[6] as f32;
        let sr = s[7] as f32;
        let center_lfe = fc * 1.02 + lfe * 0.22;
        let dl = (fl * 0.80 + center_lfe + (bl + sl) * 0.38) * SCALE_71_I16;
        let dr = (fr * 0.80 + center_lfe + (br + sr) * 0.38) * SCALE_71_I16;
        *d = [soft_limit_i16_simd(dl), soft_limit_i16_simd(dr)];
    }
}

fn process_stereo_gain_only_settled(frames: &mut [[i16; 2]], gain: f32) {
    let scale_i16 = gain * NORM_TO_I16;
    if gain < LIMITER_KNEE {
        for frame in frames.iter_mut() {
            frame[0] = round_f32_to_i16_unclamped(frame[0] as f32 * scale_i16);
            frame[1] = round_f32_to_i16_unclamped(frame[1] as f32 * scale_i16);
        }
    } else {
        // Conservative bitwise-OR upper bound on peak magnitude per 32-frame chunk:
        // quiet chunks bypass the Padé limiter completely and auto-vectorize cleanly.
        let knee_i16 = (LIMITER_KNEE_I16 / scale_i16 - 1.0).max(0.0) as u32;
        for chunk in frames.chunks_mut(32) {
            let mut or_peak = 0u32;
            for frame in chunk.iter() {
                or_peak |= frame[0].unsigned_abs() as u32 | frame[1].unsigned_abs() as u32;
            }
            if or_peak <= knee_i16 {
                for frame in chunk.iter_mut() {
                    frame[0] = round_f32_to_i16_unclamped(frame[0] as f32 * scale_i16);
                    frame[1] = round_f32_to_i16_unclamped(frame[1] as f32 * scale_i16);
                }
            } else {
                for frame in chunk.iter_mut() {
                    frame[0] = soft_limit_i16_simd(frame[0] as f32 * scale_i16);
                    frame[1] = soft_limit_i16_simd(frame[1] as f32 * scale_i16);
                }
            }
        }
    }
}

fn process_stereo_gain_only_ramped(frames: &mut [[i16; 2]], mut scale_i16: f32, step_i16: f32) {
    for frame in frames.iter_mut() {
        scale_i16 += step_i16;
        frame[0] = soft_limit_i16_simd(frame[0] as f32 * scale_i16);
        frame[1] = soft_limit_i16_simd(frame[1] as f32 * scale_i16);
    }
}

fn process_stereo_drc_only<const RAMPED: bool>(
    frames: &mut [[i16; 2]],
    mut gain_i16: f32,
    step_i16: f32,
    env: &mut f32,
    attack: f32,
    release: f32,
) {
    let mut e = *env;
    for frame in frames.iter_mut() {
        if RAMPED {
            gain_i16 += step_i16;
        }
        let l = frame[0] as f32 * INV_I16;
        let r = frame[1] as f32 * INV_I16;
        let total = gain_i16 * drc_step(&mut e, attack, release, l, r);
        frame[0] = soft_limit_i16_scalar(l * total);
        frame[1] = soft_limit_i16_scalar(r * total);
    }
    *env = e;
}

fn process_stereo_eq1<const HAS_DRC: bool, const RAMPED: bool>(
    frames: &mut [[i16; 2]],
    a: &mut ActiveBand,
    mut gain_i16: f32,
    step_i16: f32,
    env: &mut f32,
    attack: f32,
    release: f32,
) {
    let (ab0, ab1, ab2, aa1, aa2) = (a.c.b0, a.c.b1, a.c.b2, a.c.a1, a.c.a2);
    let (mut az1l, mut az2l, mut az1r, mut az2r) = (a.z1[0], a.z2[0], a.z1[1], a.z2[1]);
    let mut e = *env;
    for frame in frames.iter_mut() {
        if RAMPED {
            gain_i16 += step_i16;
        }
        let l = biquad_step(frame[0] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1l, &mut az2l);
        let r = biquad_step(frame[1] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1r, &mut az2r);
        let t = if HAS_DRC { gain_i16 * drc_step(&mut e, attack, release, l, r) } else { gain_i16 };
        *frame = [soft_limit_i16_scalar(l * t), soft_limit_i16_scalar(r * t)];
    }
    a.z1 = [az1l, az1r];
    a.z2 = [az2l, az2r];
    if HAS_DRC {
        *env = e;
    }
}

fn process_stereo_eq2<const HAS_DRC: bool, const RAMPED: bool>(
    frames: &mut [[i16; 2]],
    a: &mut ActiveBand,
    b: &mut ActiveBand,
    mut gain_i16: f32,
    step_i16: f32,
    env: &mut f32,
    attack: f32,
    release: f32,
) {
    let (ab0, ab1, ab2, aa1, aa2) = (a.c.b0, a.c.b1, a.c.b2, a.c.a1, a.c.a2);
    let (bb0, bb1, bb2, ba1, ba2) = (b.c.b0, b.c.b1, b.c.b2, b.c.a1, b.c.a2);
    let (mut az1l, mut az2l, mut az1r, mut az2r) = (a.z1[0], a.z2[0], a.z1[1], a.z2[1]);
    let (mut bz1l, mut bz2l, mut bz1r, mut bz2r) = (b.z1[0], b.z2[0], b.z1[1], b.z2[1]);
    let mut e = *env;
    for frame in frames.iter_mut() {
        if RAMPED {
            gain_i16 += step_i16;
        }
        let l = biquad_step(frame[0] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1l, &mut az2l);
        let l = biquad_step(l, bb0, bb1, bb2, ba1, ba2, &mut bz1l, &mut bz2l);
        let r = biquad_step(frame[1] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1r, &mut az2r);
        let r = biquad_step(r, bb0, bb1, bb2, ba1, ba2, &mut bz1r, &mut bz2r);
        let t = if HAS_DRC { gain_i16 * drc_step(&mut e, attack, release, l, r) } else { gain_i16 };
        *frame = [soft_limit_i16_scalar(l * t), soft_limit_i16_scalar(r * t)];
    }
    a.z1 = [az1l, az1r];
    a.z2 = [az2l, az2r];
    b.z1 = [bz1l, bz1r];
    b.z2 = [bz2l, bz2r];
    if HAS_DRC {
        *env = e;
    }
}

fn process_stereo_eq3<const HAS_DRC: bool, const RAMPED: bool>(
    frames: &mut [[i16; 2]],
    a: &mut ActiveBand,
    b: &mut ActiveBand,
    c: &mut ActiveBand,
    mut gain_i16: f32,
    step_i16: f32,
    env: &mut f32,
    attack: f32,
    release: f32,
) {
    let (ab0, ab1, ab2, aa1, aa2) = (a.c.b0, a.c.b1, a.c.b2, a.c.a1, a.c.a2);
    let (bb0, bb1, bb2, ba1, ba2) = (b.c.b0, b.c.b1, b.c.b2, b.c.a1, b.c.a2);
    let (cb0, cb1, cb2, ca1, ca2) = (c.c.b0, c.c.b1, c.c.b2, c.c.a1, c.c.a2);
    let (mut az1l, mut az2l, mut az1r, mut az2r) = (a.z1[0], a.z2[0], a.z1[1], a.z2[1]);
    let (mut bz1l, mut bz2l, mut bz1r, mut bz2r) = (b.z1[0], b.z2[0], b.z1[1], b.z2[1]);
    let (mut cz1l, mut cz2l, mut cz1r, mut cz2r) = (c.z1[0], c.z2[0], c.z1[1], c.z2[1]);
    let mut e = *env;
    for frame in frames.iter_mut() {
        if RAMPED {
            gain_i16 += step_i16;
        }
        let l = biquad_step(frame[0] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1l, &mut az2l);
        let l = biquad_step(l, bb0, bb1, bb2, ba1, ba2, &mut bz1l, &mut bz2l);
        let l = biquad_step(l, cb0, cb1, cb2, ca1, ca2, &mut cz1l, &mut cz2l);
        let r = biquad_step(frame[1] as f32 * INV_I16, ab0, ab1, ab2, aa1, aa2, &mut az1r, &mut az2r);
        let r = biquad_step(r, bb0, bb1, bb2, ba1, ba2, &mut bz1r, &mut bz2r);
        let r = biquad_step(r, cb0, cb1, cb2, ca1, ca2, &mut cz1r, &mut cz2r);
        let t = if HAS_DRC { gain_i16 * drc_step(&mut e, attack, release, l, r) } else { gain_i16 };
        *frame = [soft_limit_i16_scalar(l * t), soft_limit_i16_scalar(r * t)];
    }
    a.z1 = [az1l, az1r];
    a.z2 = [az2l, az2r];
    b.z1 = [bz1l, bz1r];
    b.z2 = [bz2l, bz2r];
    c.z1 = [cz1l, cz1r];
    c.z2 = [cz2l, cz2r];
    if HAS_DRC {
        *env = e;
    }
}

#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

/// Exact `#![no_std]` IEEE-754 square root (bit-seed + 3 Newton-Raphson steps).
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    0.5 * (y + x / y)
}

/// Accurate `(sin(w), cos(w))` for `w` in `[0, PI]` using range reduction to `[0, PI/2]`.
#[inline]
fn sin_cos_omega(w: f32) -> (f32, f32) {
    let w = w.clamp(0.0, PI);
    let (t, cos_sign) = if w > HALF_PI { (PI - w, -1.0f32) } else { (w, 1.0f32) };
    let t2 = t * t;
    let sin_t = t * (1.0 + t2 * (-1.0 / 6.0 + t2 * (1.0 / 120.0 + t2 * (-1.0 / 5040.0 + t2 * (1.0 / 362_880.0)))));
    let cos_t = 1.0 + t2 * (-0.5 + t2 * (1.0 / 24.0 + t2 * (-1.0 / 720.0 + t2 * (1.0 / 40_320.0))));
    (sin_t, cos_sign * cos_t)
}

#[inline]
fn db_quarter_amp(db: i8) -> f32 {
    let idx = (db.clamp(-12, 12) + 12) as usize;
    DB_QUARTER_AMP[idx]
}

#[inline]
fn one_pole_coeff(sample_rate: u32, tau_seconds: f32) -> f32 {
    let x = 1.0 / (sample_rate as f32 * tau_seconds).max(1.0);
    // `1 - exp(-x)` via [2/2] Padé on small positive `x`.
    let x2 = x * x;
    let exp_neg = (1.0 - 0.5 * x + x2 * (1.0 / 12.0)) / (1.0 + 0.5 * x + x2 * (1.0 / 12.0));
    (1.0 - exp_neg).clamp(0.000_01, 1.0)
}

fn design_low_shelf(fs: f32, f0: f32, gain_db: i8) -> BiquadCoeffs {
    if gain_db == 0 {
        return BiquadCoeffs::default();
    }
    let a = db_quarter_amp(gain_db);
    let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
    let (sin_w0, cos_w0) = sin_cos_omega(w0);
    // Shelf slope `S = 1.0` -> `alpha = sin(w0)/2 * sqrt(2) = sin(w0) * 0.70710678`.
    let two_sqrt_a_alpha = 2.0 * sqrt_f32(a) * (sin_w0 * 0.70710678);
    let ap1 = a + 1.0;
    let am1 = a - 1.0;
    let a0 = ap1 + am1 * cos_w0 + two_sqrt_a_alpha;
    let inv_a0 = 1.0 / a0;
    BiquadCoeffs::from_df2t(
        a * (ap1 - am1 * cos_w0 + two_sqrt_a_alpha) * inv_a0,
        2.0 * a * (am1 - ap1 * cos_w0) * inv_a0,
        a * (ap1 - am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        -2.0 * (am1 + ap1 * cos_w0) * inv_a0,
        (ap1 + am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
    )
}

fn design_peaking(fs: f32, f0: f32, q: f32, gain_db: i8) -> BiquadCoeffs {
    if gain_db == 0 {
        return BiquadCoeffs::default();
    }
    let a = db_quarter_amp(gain_db);
    let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
    let (sin_w0, cos_w0) = sin_cos_omega(w0);
    let alpha = sin_w0 / (2.0 * q);
    let a0 = 1.0 + alpha / a;
    let inv_a0 = 1.0 / a0;
    BiquadCoeffs::from_df2t(
        (1.0 + alpha * a) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha * a) * inv_a0,
        (-2.0 * cos_w0) * inv_a0,
        (1.0 - alpha / a) * inv_a0,
    )
}

fn design_high_shelf(fs: f32, f0: f32, gain_db: i8) -> BiquadCoeffs {
    if gain_db == 0 {
        return BiquadCoeffs::default();
    }
    let a = db_quarter_amp(gain_db);
    let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
    let (sin_w0, cos_w0) = sin_cos_omega(w0);
    let two_sqrt_a_alpha = 2.0 * sqrt_f32(a) * (sin_w0 * 0.70710678);
    let ap1 = a + 1.0;
    let am1 = a - 1.0;
    let a0 = ap1 - am1 * cos_w0 + two_sqrt_a_alpha;
    let inv_a0 = 1.0 / a0;
    BiquadCoeffs::from_df2t(
        a * (ap1 + am1 * cos_w0 + two_sqrt_a_alpha) * inv_a0,
        -2.0 * a * (am1 + ap1 * cos_w0) * inv_a0,
        a * (ap1 + am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
        2.0 * (am1 - ap1 * cos_w0) * inv_a0,
        (ap1 - am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
    )
}

/// Linear below `0.84` full-scale; smooth `C^1` Padé `tanh` knee above `0.84` into `[-32767, 32767]`.
#[inline]
pub fn float_to_i16_soft_limited(x: f32) -> i16 {
    let ax = if x.is_nan() { 0.0 } else { abs_f32(x) };
    let u = ((ax - LIMITER_KNEE) * INV_LIMITER_HEADROOM).max(0.0).min(3.0);
    let u2 = u * u;
    let shaped = (u * (27.0 + u2)) / (27.0 + 9.0 * u2);
    let mag_i16 = (ax.min(LIMITER_KNEE) + LIMITER_HEADROOM * shaped) * I16_MAX_F32;
    let sign = x.to_bits() & 0x8000_0000;
    let signed = f32::from_bits(mag_i16.to_bits() | sign);
    let half = f32::from_bits(0x3f00_0000 | sign);
    (signed + half) as i32 as i16
}
