// SPDX-License-Identifier: GPL-3.0-only
//! SYMP SMS-V5 Hybrid Sample-Modeling Acoustic Engine (`#![no_std]` + `alloc`, zero audio-thread allocs).
//!
//! Uses multi-pitch × multi-dynamic 48-harmonic time-varying spectral trajectories and real 160 ms
//! non-harmonic attack-transient residuals extracted from clean-room anechoic/close-miked CC0
//! recordings (Iowa MIS & VCSL/VSCO-2 CE). Achieves natural acoustic timbre, zero broadband sustain
//! hiss, continuous CC11 dynamic morphing, and phase-locked legato transitions in ~1.5 MB total.

use alloc::vec::Vec;
use core::f32::consts::TAU;
use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

#[allow(unused_imports)]
use crate::no_std_math::FloatExt;
use crate::primitives::SrDcBlocker;
use crate::space::{soft_limit, FdnSpace};

const SMS5_MAGIC: [u8; 4] = *b"SMS5";
const NUM_HARMONICS: usize = 48;
const NUM_FRAMES: usize = 32;
const ATTACK_RES_SR: f32 = 24_000.0;
const ATTACK_RES_LEN: usize = 3840;
const MAX_VOICES: usize = 16;

static BANK_VIOLIN: &[u8] = include_bytes!("../assets/sms_v5_violin.bin");
static BANK_CELLO: &[u8] = include_bytes!("../assets/sms_v5_cello.bin");
static BANK_TENOR_SAX: &[u8] = include_bytes!("../assets/sms_v5_tenor_sax.bin");
static BANK_TRUMPET: &[u8] = include_bytes!("../assets/sms_v5_trumpet.bin");
static BANK_GRAND: &[u8] = include_bytes!("../assets/sms_v5_grand.bin");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SmsV5Instrument {
    SoloViolin = 0,
    SoloCello = 1,
    TenorSax = 2,
    ConcertTrumpet = 3,
    ConcertGrand = 4,
}

impl SmsV5Instrument {
    pub const ALL: [Self; 5] = [
        Self::SoloViolin,
        Self::SoloCello,
        Self::TenorSax,
        Self::ConcertTrumpet,
        Self::ConcertGrand,
    ];

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::SoloViolin,
            1 => Self::SoloCello,
            2 => Self::TenorSax,
            3 => Self::ConcertTrumpet,
            _ => Self::ConcertGrand,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::SoloViolin => "Solo Violin V5 (Hybrid SMS)",
            Self::SoloCello => "Solo Cello V5 (Hybrid SMS)",
            Self::TenorSax => "Tenor Sax V5 (Hybrid SMS)",
            Self::ConcertTrumpet => "Concert Trumpet V5 (Hybrid SMS)",
            Self::ConcertGrand => "Concert Grand V5 (Hybrid SMS)",
        }
    }

    pub const fn category(self) -> &'static str {
        match self {
            Self::SoloViolin | Self::SoloCello => "Strings",
            Self::TenorSax => "Woodwinds",
            Self::ConcertTrumpet => "Brass",
            Self::ConcertGrand => "Keys",
        }
    }

    pub const fn bank_bytes(self) -> &'static [u8] {
        match self {
            Self::SoloViolin => BANK_VIOLIN,
            Self::SoloCello => BANK_CELLO,
            Self::TenorSax => BANK_TENOR_SAX,
            Self::ConcertTrumpet => BANK_TRUMPET,
            Self::ConcertGrand => BANK_GRAND,
        }
    }

    pub const fn is_polyphonic(self) -> bool {
        matches!(self, Self::ConcertGrand)
    }

    pub const fn default_vibrato_rate(self) -> f32 {
        match self {
            Self::SoloViolin => 5.6,
            Self::SoloCello => 5.0,
            Self::TenorSax => 5.1,
            Self::ConcertTrumpet => 5.4,
            Self::ConcertGrand => 0.0,
        }
    }

    pub const fn default_vibrato_depth(self) -> f32 {
        match self {
            Self::SoloViolin => 0.32,
            Self::SoloCello => 0.28,
            Self::TenorSax => 0.22,
            Self::ConcertTrumpet => 0.16,
            Self::ConcertGrand => 0.0,
        }
    }

    pub const fn default_portamento_ms(self) -> f32 {
        match self {
            Self::SoloViolin => 34.0,
            Self::SoloCello => 46.0,
            Self::TenorSax => 28.0,
            Self::ConcertTrumpet => 18.0,
            Self::ConcertGrand => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct ZoneHeader {
    midi: u8,
    dyn_layer: u8,
    amp_scale: f32,
    amps_offset: usize,
    res_offset: usize,
}

struct SmsV5Bank {
    bytes: &'static [u8],
    is_percussive: bool,
    frame_times: [f32; NUM_FRAMES],
    zones: Vec<ZoneHeader>,
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_i16_le(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

impl SmsV5Bank {
    fn parse(bytes: &'static [u8]) -> Self {
        let mut frame_times = [0.0f32; NUM_FRAMES];
        let mut zones = Vec::new();
        if bytes.len() < 16 + NUM_FRAMES * 4 || bytes[0..4] != SMS5_MAGIC {
            return Self {
                bytes,
                is_percussive: false,
                frame_times,
                zones,
            };
        }
        let num_zones = read_u16_le(bytes, 6) as usize;
        let flags = read_u16_le(bytes, 14);
        let is_percussive = (flags & 1) != 0;

        let mut off = 16usize;
        for ft in &mut frame_times {
            *ft = read_f32_le(bytes, off);
            off += 4;
        }

        let amps_bytes = NUM_FRAMES * NUM_HARMONICS * 2;
        let res_bytes = ATTACK_RES_LEN * 2;
        let zone_stride = 8 + amps_bytes + res_bytes;

        zones.reserve(num_zones);
        for _ in 0..num_zones {
            if off + zone_stride > bytes.len() {
                break;
            }
            let midi = bytes[off];
            let dyn_layer = bytes[off + 1];
            let amp_scale = read_f32_le(bytes, off + 4);
            let amps_offset = off + 8;
            let res_offset = amps_offset + amps_bytes;
            zones.push(ZoneHeader {
                midi,
                dyn_layer,
                amp_scale,
                amps_offset,
                res_offset,
            });
            off += zone_stride;
        }

        Self {
            bytes,
            is_percussive,
            frame_times,
            zones,
        }
    }

    #[inline]
    fn zone_amp(&self, z: &ZoneHeader, frame: usize, harm: usize) -> f32 {
        let idx = frame * NUM_HARMONICS + harm;
        let q = read_u16_le(self.bytes, z.amps_offset + idx * 2) as f32;
        (q / 65535.0) * z.amp_scale
    }

    #[inline]
    fn zone_res(&self, z: &ZoneHeader, sample_idx: usize) -> f32 {
        if sample_idx >= ATTACK_RES_LEN {
            return 0.0;
        }
        let q = read_i16_le(self.bytes, z.res_offset + sample_idx * 2) as f32;
        q / 32767.0
    }

    /// Finds the two bracketing zone indices for `(midi, dyn_layer)` and the pitch interpolation
    /// weight `alpha` in `[0.0, 1.0]`.
    fn find_pitch_pair(&self, midi: f32, dyn_layer: u8) -> (usize, usize, f32) {
        let mut lo_idx = None;
        let mut lo_dist = f32::MAX;
        let mut hi_idx = None;
        let mut hi_dist = f32::MAX;
        let mut any_idx = 0usize;
        let mut any_dist = f32::MAX;

        for (i, z) in self.zones.iter().enumerate() {
            let d_all = (z.midi as f32 - midi).abs() + (z.dyn_layer as f32 - dyn_layer as f32).abs() * 0.25;
            if d_all < any_dist {
                any_dist = d_all;
                any_idx = i;
            }
            if z.dyn_layer != dyn_layer {
                continue;
            }
            let zm = z.midi as f32;
            if zm <= midi {
                let d = midi - zm;
                if d < lo_dist {
                    lo_dist = d;
                    lo_idx = Some(i);
                }
            }
            if zm >= midi {
                let d = zm - midi;
                if d < hi_dist {
                    hi_dist = d;
                    hi_idx = Some(i);
                }
            }
        }

        match (lo_idx, hi_idx) {
            (Some(a), Some(b)) => {
                if a == b {
                    (a, b, 0.0)
                } else {
                    let ma = self.zones[a].midi as f32;
                    let mb = self.zones[b].midi as f32;
                    let alpha = ((midi - ma) / (mb - ma).max(1e-4)).clamp(0.0, 1.0);
                    (a, b, alpha)
                }
            }
            (Some(a), None) => (a, a, 0.0),
            (None, Some(b)) => (b, b, 0.0),
            (None, None) => (any_idx, any_idx, 0.0),
        }
    }

    /// Evaluates bilinearly interpolated harmonic amplitudes `[0..NUM_HARMONICS]` at `(midi, dyn_norm, time_s)`.
    fn eval_harmonics(
        &self,
        midi: f32,
        dyn_norm: f32,
        time_s: f32,
        out: &mut [f32; NUM_HARMONICS],
    ) {
        if self.zones.is_empty() {
            out.fill(0.0);
            return;
        }
        // Map time_s to (frame0, frame1, frac)
        let last_t = self.frame_times[NUM_FRAMES - 1];
        let t_eval = if self.is_percussive {
            time_s.min(last_t)
        } else if time_s <= last_t {
            time_s
        } else {
            // Smooth cosine-eased ping-pong sustain loop strictly inside the steady-state core (frames 17..29)
            let loop_start = self.frame_times[17];
            let loop_end = self.frame_times[NUM_FRAMES - 3];
            let span = (loop_end - loop_start).max(0.05);
            let phase = ((time_s - loop_start) / span) % 2.0;
            let tri = if phase <= 1.0 { phase } else { 2.0 - phase };
            let eased = 0.5 - 0.5 * (tri * core::f32::consts::PI).cos();
            loop_start + eased * span
        };

        let mut f0 = 0usize;
        while f0 + 1 < NUM_FRAMES && self.frame_times[f0 + 1] <= t_eval {
            f0 += 1;
        }
        let f1 = (f0 + 1).min(NUM_FRAMES - 1);
        let ft = if f1 > f0 {
            let denom = (self.frame_times[f1] - self.frame_times[f0]).max(1e-5);
            ((t_eval - self.frame_times[f0]) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Dynamic layer interpolation (0 = pp, 1 = mf, 2 = ff)
        let d_scaled = dyn_norm.clamp(0.0, 1.0) * 2.0;
        let (d0, d1, df) = if d_scaled <= 1.0 {
            (0u8, 1u8, d_scaled)
        } else {
            (1u8, 2u8, d_scaled - 1.0)
        };

        let (p0a, p0b, pa0) = self.find_pitch_pair(midi, d0);
        let (p1a, p1b, pa1) = self.find_pitch_pair(midi, d1);

        let z0a = &self.zones[p0a];
        let z0b = &self.zones[p0b];
        let z1a = &self.zones[p1a];
        let z1b = &self.zones[p1b];

        for k in 0..NUM_HARMONICS {
            let a0a = self.zone_amp(z0a, f0, k) * (1.0 - ft) + self.zone_amp(z0a, f1, k) * ft;
            let a0b = self.zone_amp(z0b, f0, k) * (1.0 - ft) + self.zone_amp(z0b, f1, k) * ft;
            let v0 = a0a * (1.0 - pa0) + a0b * pa0;

            let a1a = self.zone_amp(z1a, f0, k) * (1.0 - ft) + self.zone_amp(z1a, f1, k) * ft;
            let a1b = self.zone_amp(z1b, f0, k) * (1.0 - ft) + self.zone_amp(z1b, f1, k) * ft;
            let v1 = a1a * (1.0 - pa1) + a1b * pa1;

            out[k] = v0 * (1.0 - df) + v1 * df;
        }
    }

    /// Evaluates the interpolated real 160 ms attack transient residual at `res_pos` (in 24 kHz samples).
    #[inline]
    fn eval_attack_residual(&self, midi: f32, dyn_norm: f32, res_pos: f32) -> f32 {
        if self.zones.is_empty() || res_pos < 0.0 || res_pos >= (ATTACK_RES_LEN - 1) as f32 {
            return 0.0;
        }
        let i0 = res_pos as usize;
        let frac = res_pos - i0 as f32;
        let d_layer = if dyn_norm < 0.35 {
            0
        } else if dyn_norm < 0.72 {
            1
        } else {
            2
        };
        let (za, zb, pa) = self.find_pitch_pair(midi, d_layer);
        let z_a = &self.zones[za];
        let z_b = &self.zones[zb];
        let s_a = self.zone_res(z_a, i0) * (1.0 - frac) + self.zone_res(z_a, i0 + 1) * frac;
        let s_b = self.zone_res(z_b, i0) * (1.0 - frac) + self.zone_res(z_b, i0 + 1) * frac;
        s_a * (1.0 - pa) + s_b * pa
    }
}

/// Smooth analytical wooden-body resonance curve for formant-coupled bowed-string vibrato.
/// Evaluated as a ratio `body(fk_vib) / body(fk_nom)` so static pitch has exact unity gain (1.0),
/// while vibrato and portamento naturally sweep harmonics across fixed spruce/maple body modes.
#[inline]
fn wood_body_response(freq_hz: f32, is_violin: bool) -> f32 {
    let modes: [(f32, f32, f32); 4] = if is_violin {
        // Violin: A0 (275 Hz), B1- (465 Hz), B1+ (535 Hz), Bridge Hill (2450 Hz)
        [
            (275.0, 58.0, 0.45),
            (465.0, 88.0, 0.55),
            (535.0, 96.0, 0.50),
            (2450.0, 920.0, 0.65),
        ]
    } else {
        // Cello: A0 (98 Hz), B1- (175 Hz), B1+ (215 Hz), Bridge Hill (1220 Hz)
        [
            (98.0, 22.0, 0.50),
            (175.0, 36.0, 0.55),
            (215.0, 44.0, 0.45),
            (1220.0, 520.0, 0.60),
        ]
    };
    let mut r = 1.0f32;
    for &(fc, bw, gain) in &modes {
        let d = (freq_hz - fc) / bw;
        r += gain / (1.0 + d * d);
    }
    r
}

#[derive(Clone)]
struct SmsV5Voice {
    active: bool,
    held: bool,
    sustained: bool,
    note: u8,
    target_midi: f32,
    current_midi: f32,
    velocity: f32,
    age_s: f32,
    release_env: f32,
    legato_dip_s: f32,
    res_pos: f32,
    res_active: bool,
    vib_phase: f32,
    drift_phase: f32,
    harm_phases: [f32; NUM_HARMONICS],
    cur_amps: [f32; NUM_HARMONICS],
    target_amps: [f32; NUM_HARMONICS],
    control_countdown: usize,
    birth_order: u64,
}

impl Default for SmsV5Voice {
    fn default() -> Self {
        Self {
            active: false,
            held: false,
            sustained: false,
            note: 60,
            target_midi: 60.0,
            current_midi: 60.0,
            velocity: 0.8,
            age_s: 0.0,
            release_env: 0.0,
            legato_dip_s: 1.0,
            res_pos: 0.0,
            res_active: false,
            vib_phase: 0.0,
            drift_phase: 0.0,
            harm_phases: [0.0; NUM_HARMONICS],
            cur_amps: [0.0; NUM_HARMONICS],
            target_amps: [0.0; NUM_HARMONICS],
            control_countdown: 0,
            birth_order: 0,
        }
    }
}

pub const SMS_V5_PARAM_COUNT: usize = 10;
pub const SMS_V5_PRESET_COUNT: usize = 5;

pub const SMS_V5_PARAM_SPECS: [ParamSpec; SMS_V5_PARAM_COUNT] = [
    ParamSpec::new(0, "Instrument", "Model", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(1, "Expression", "Perf", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(2, "Attack Residual", "Tone", 0.0, 1.5, 0.75, "", false),
    ParamSpec::new(3, "Brightness", "Tone", -1.0, 1.0, 0.0, "", false),
    ParamSpec::new(4, "Vibrato Depth", "Perf", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(5, "Vibrato Rate", "Perf", 3.0, 8.0, 5.5, "Hz", false),
    ParamSpec::new(6, "Portamento", "Perf", 0.0, 200.0, 32.0, "ms", false),
    ParamSpec::new(7, "Release", "Env", 20.0, 1500.0, 180.0, "ms", false),
    ParamSpec::new(8, "Room Space", "Space", 0.0, 0.65, 0.18, "", false),
    ParamSpec::new(9, "Master Gain", "Out", 0.0, 2.0, 1.0, "", false),
];

/// Hybrid Sample-Modeling V5 Engine (`impl SympInstrument + Send`).
pub struct SympSmsV5Engine {
    sr: f32,
    instrument: SmsV5Instrument,
    banks: [SmsV5Bank; 5],
    voices: Vec<SmsV5Voice>,
    voice_counter: u64,
    // Controls
    expression: f32,
    cc11: f32,
    cc1_mod: f32,
    pitch_bend_semi: f32,
    sustain_pedal: bool,
    attack_residual_gain: f32,
    brightness: f32,
    vibrato_depth: f32,
    vibrato_rate: f32,
    portamento_ms: f32,
    release_ms: f32,
    room_mix: f32,
    master_gain: f32,
    // Output stage
    space: FdnSpace,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympSmsV5Engine {
    pub fn new(sample_rate: f32, instrument: SmsV5Instrument) -> Self {
        let sr = sample_rate.clamp(16_000.0, 192_000.0);
        let banks = [
            SmsV5Bank::parse(SmsV5Instrument::SoloViolin.bank_bytes()),
            SmsV5Bank::parse(SmsV5Instrument::SoloCello.bank_bytes()),
            SmsV5Bank::parse(SmsV5Instrument::TenorSax.bank_bytes()),
            SmsV5Bank::parse(SmsV5Instrument::ConcertTrumpet.bank_bytes()),
            SmsV5Bank::parse(SmsV5Instrument::ConcertGrand.bank_bytes()),
        ];
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for _ in 0..MAX_VOICES {
            voices.push(SmsV5Voice::default());
        }
        let mut eng = Self {
            sr,
            instrument,
            banks,
            voices,
            voice_counter: 1,
            expression: 0.78,
            cc11: 0.78,
            cc1_mod: 0.0,
            pitch_bend_semi: 0.0,
            sustain_pedal: false,
            attack_residual_gain: 0.75,
            brightness: 0.0,
            vibrato_depth: instrument.default_vibrato_depth(),
            vibrato_rate: instrument.default_vibrato_rate(),
            portamento_ms: instrument.default_portamento_ms(),
            release_ms: if instrument.is_polyphonic() { 320.0 } else { 140.0 },
            room_mix: 0.18,
            master_gain: 1.0,
            space: FdnSpace::new(sr),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
        };
        eng.load_preset(instrument as usize);
        eng
    }

    pub fn default_engine(sample_rate: f32) -> Self {
        Self::new(sample_rate, SmsV5Instrument::SoloViolin)
    }

    fn note_on(&mut self, note: u8, vel: f32) {
        let v_clamped = vel.clamp(0.05, 1.0);
        let bank = &self.banks[self.instrument as usize];
        self.voice_counter += 1;

        if !self.instrument.is_polyphonic() {
            // Expressive monophonic legato engine (Violin, Cello, Tenor Sax, Trumpet)
            let v = &mut self.voices[0];
            let was_legato = v.active && v.held;
            v.note = note;
            v.target_midi = note as f32;
            v.velocity = v_clamped;
            v.held = true;
            v.sustained = false;
            v.release_env = 1.0;
            v.birth_order = self.voice_counter;

            if was_legato {
                // Phase-locked continuous legato! Keep harmonic phases intact, reset age_s to
                // the rich steady-state core (0.16s). Bowed strings keep their continuous real
                // bow-hair residual active; winds/brass suppress detached tongue-attack residual.
                v.legato_dip_s = 0.0;
                v.age_s = 0.16;
                v.res_active = matches!(
                    self.instrument,
                    SmsV5Instrument::SoloViolin | SmsV5Instrument::SoloCello
                );
                v.control_countdown = 0;
            } else {
                v.active = true;
                v.current_midi = note as f32;
                v.age_s = 0.0;
                v.legato_dip_s = 1.0;
                v.res_pos = 0.0;
                v.res_active = true;
                v.vib_phase = 0.0;
                v.control_countdown = 0;
                if matches!(
                    self.instrument,
                    SmsV5Instrument::SoloViolin | SmsV5Instrument::SoloCello
                ) {
                    // Phase-coherent Helmholtz onset for bowed strings
                    v.harm_phases.fill(0.0);
                } else {
                    // Spread initial harmonic phases slightly to avoid artificial impulse crest spike
                    for (k, ph) in v.harm_phases.iter_mut().enumerate() {
                        *ph = (k as f32 * 0.618034) % 1.0;
                    }
                }
                v.cur_amps.fill(0.0);
                let dyn_n = (self.expression * self.cc11 * 0.7 + v_clamped * 0.3).clamp(0.05, 1.0);
                bank.eval_harmonics(v.current_midi, dyn_n, 0.0, &mut v.target_amps);
            }
            return;
        }

        // Polyphonic engine (Concert Grand Piano)
        let slot = self
            .voices
            .iter()
            .position(|v| !v.active)
            .or_else(|| {
                self.voices
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, v)| v.birth_order)
                    .map(|(i, _)| i)
            })
            .unwrap_or(0);

        let v = &mut self.voices[slot];
        v.active = true;
        v.held = true;
        v.sustained = false;
        v.note = note;
        v.target_midi = note as f32;
        v.current_midi = note as f32;
        v.velocity = v_clamped;
        v.age_s = 0.0;
        v.release_env = 1.0;
        v.legato_dip_s = 1.0;
        v.res_pos = 0.0;
        v.res_active = true;
        v.control_countdown = 0;
        v.birth_order = self.voice_counter;
        for (k, ph) in v.harm_phases.iter_mut().enumerate() {
            *ph = (k as f32 * 0.381966) % 1.0;
        }
        v.cur_amps.fill(0.0);
        bank.eval_harmonics(v.current_midi, v_clamped, 0.0, &mut v.target_amps);
    }

    fn note_off(&mut self, note: u8) {
        if !self.instrument.is_polyphonic() {
            if self.voices[0].active && self.voices[0].note == note {
                self.voices[0].held = false;
            }
            return;
        }
        for v in &mut self.voices {
            if v.active && v.note == note && v.held {
                v.held = false;
                if self.sustain_pedal {
                    v.sustained = true;
                }
            }
        }
    }

    fn handle_cc(&mut self, cc: u8, value: f32) {
        let v = value.clamp(0.0, 1.0);
        match cc {
            1 => self.cc1_mod = v,
            2 | 11 => self.cc11 = v.max(0.04),
            64 => {
                let down = v >= 0.5;
                if self.sustain_pedal && !down {
                    for voice in &mut self.voices {
                        voice.sustained = false;
                    }
                }
                self.sustain_pedal = down;
            }
            120 | 123 => {
                for voice in &mut self.voices {
                    voice.held = false;
                    voice.sustained = false;
                }
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympSmsV5Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.sms_v5"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Acoustic V5 (Hybrid SMS)"
    }

    fn category(&self) -> &'static str {
        "Acoustic"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SMS_V5_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.instrument as usize as f32,
            1 => self.expression,
            2 => self.attack_residual_gain,
            3 => self.brightness,
            4 => self.vibrato_depth,
            5 => self.vibrato_rate,
            6 => self.portamento_ms,
            7 => self.release_ms,
            8 => self.room_mix,
            9 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        let v = if idx < SMS_V5_PARAM_COUNT {
            SMS_V5_PARAM_SPECS[idx].clamp(value)
        } else {
            return;
        };
        match id {
            0 => self.load_preset(v as usize),
            1 => self.expression = v,
            2 => self.attack_residual_gain = v,
            3 => self.brightness = v,
            4 => self.vibrato_depth = v,
            5 => self.vibrato_rate = v,
            6 => self.portamento_ms = v,
            7 => self.release_ms = v,
            8 => self.room_mix = v,
            9 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        SMS_V5_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let inst = SmsV5Instrument::from_index(index);
        PresetMeta {
            index: inst as usize,
            name: inst.name(),
            category: inst.category(),
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let inst = SmsV5Instrument::from_index(index);
        self.instrument = inst;
        self.vibrato_depth = inst.default_vibrato_depth();
        self.vibrato_rate = inst.default_vibrato_rate();
        self.portamento_ms = inst.default_portamento_ms();
        self.release_ms = match inst {
            SmsV5Instrument::ConcertGrand => 340.0,
            SmsV5Instrument::SoloCello => 200.0,
            SmsV5Instrument::SoloViolin => 160.0,
            SmsV5Instrument::TenorSax => 110.0,
            SmsV5Instrument::ConcertTrumpet => 95.0,
        };
        self.attack_residual_gain = match inst {
            SmsV5Instrument::ConcertGrand => 1.05,
            SmsV5Instrument::SoloViolin => 0.72,
            SmsV5Instrument::SoloCello => 0.68,
            SmsV5Instrument::TenorSax => 0.68,
            SmsV5Instrument::ConcertTrumpet => 0.60,
        };
        self.room_mix = match inst {
            SmsV5Instrument::ConcertGrand => 0.22,
            SmsV5Instrument::SoloViolin | SmsV5Instrument::SoloCello => 0.22,
            SmsV5Instrument::TenorSax => 0.16,
            SmsV5Instrument::ConcertTrumpet => 0.19,
        };
        self.reset();
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.clamp(16_000.0, 192_000.0);
        self.space = FdnSpace::new(self.sr);
        self.dc_l = SrDcBlocker::new(self.sr, 18.0);
        self.dc_r = SrDcBlocker::new(self.sr, 18.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            *v = SmsV5Voice::default();
        }
        self.sustain_pedal = false;
        self.pitch_bend_semi = 0.0;
        self.cc1_mod = 0.0;
        self.cc11 = self.expression;
        self.space = FdnSpace::new(self.sr);
        self.dc_l = SrDcBlocker::new(self.sr, 18.0);
        self.dc_r = SrDcBlocker::new(self.sr, 18.0);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let inv_sr = 1.0 / self.sr;
        let res_step = ATTACK_RES_SR * inv_sr;
        let nyq_lo = 0.40 * self.sr;
        let nyq_hi = 0.45 * self.sr;
        let port_alpha = if self.portamento_ms > 0.5 {
            1.0 - (-1.0 / (self.portamento_ms * 0.001 * self.sr)).exp()
        } else {
            1.0
        };
        let rel_mult = (-6.9078 / (self.release_ms.max(10.0) * 0.001 * self.sr)).exp();
        let amp_smooth = 1.0 - (-1.0 / (0.004 * self.sr)).exp();
        let is_poly = self.instrument.is_polyphonic();
        let is_grand = matches!(self.instrument, SmsV5Instrument::ConcertGrand);
        let is_violin = matches!(self.instrument, SmsV5Instrument::SoloViolin);
        let is_bowed = matches!(
            self.instrument,
            SmsV5Instrument::SoloViolin | SmsV5Instrument::SoloCello
        );
        let is_sax = matches!(self.instrument, SmsV5Instrument::TenorSax);

        let mut ev_idx = 0usize;
        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc, value } => self.handle_cc(cc, value),
                    SympEventKind::ChannelPressure { pressure } => {
                        self.cc11 = pressure.clamp(0.05, 1.0);
                    }
                    SympEventKind::ParamSet { .. } => {}
                    _ => {}
                }
                ev_idx += 1;
            }

            let bank = &self.banks[self.instrument as usize];
            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;

            let max_v = if is_poly { MAX_VOICES } else { 1 };
            for vi in 0..max_v {
                let v = &mut self.voices[vi];
                if !v.active {
                    continue;
                }

                // Pitch glide
                v.current_midi += (v.target_midi - v.current_midi) * port_alpha;
                v.age_s += inv_sr;

                // Release envelope
                if !v.held && !v.sustained {
                    v.release_env *= rel_mult;
                    if v.release_env < 1e-4 {
                        v.active = false;
                        continue;
                    }
                } else if is_grand && v.age_s > 6.5 {
                    v.release_env *= rel_mult;
                    if v.release_env < 1e-4 {
                        v.active = false;
                        continue;
                    }
                }

                // Subtle legato bow-change / tongue-rearticulation dip (28 ms)
                let legato_gain = if v.legato_dip_s < 0.032 {
                    v.legato_dip_s += inv_sr;
                    let u = (v.legato_dip_s / 0.032).clamp(0.0, 1.0);
                    1.0 - 0.24 * (u * core::f32::consts::PI).sin()
                } else {
                    1.0
                };

                // Human vibrato with natural 220 ms delayed onset
                let eff_vib_depth = (self.vibrato_depth + self.cc1_mod * 0.55).clamp(0.0, 1.0);
                let vib_ramp = ((v.age_s - 0.18) / 0.28).clamp(0.0, 1.0);
                v.vib_phase = (v.vib_phase + self.vibrato_rate * inv_sr) % 1.0;
                v.drift_phase = (v.drift_phase + 0.37 * inv_sr) % 1.0;
                let vib_wave = (v.vib_phase * TAU).sin()
                    * (0.88 + 0.12 * (v.drift_phase * TAU).sin());
                // Max ~28 cents vibrato at depth=1.0
                let vib_semi = vib_wave * eff_vib_depth * vib_ramp * 0.28;
                // Natural vibrato amplitude/brightness shimmer (body-resonance FM->AM coupling)
                let vib_am = 1.0 + vib_wave * eff_vib_depth * vib_ramp * 0.065;

                let dyn_norm = if is_poly {
                    v.velocity
                } else {
                    (self.expression * self.cc11 * 0.72 + v.velocity * 0.28).clamp(0.05, 1.0)
                };

                // Control-rate harmonic table refresh every 32 samples (~0.67 ms)
                if v.control_countdown == 0 {
                    bank.eval_harmonics(v.current_midi, dyn_norm, v.age_s, &mut v.target_amps);
                    v.control_countdown = 32;
                } else {
                    v.control_countdown -= 1;
                }

                let f0_nom = midi_note_to_hz(v.current_midi + self.pitch_bend_semi);
                let f0 = midi_note_to_hz(v.current_midi + self.pitch_bend_semi + vib_semi);
                // Subtle piano stiffness inharmonicity B(note)
                let inharm_b = if is_grand {
                    0.00018 * 2.0f32.powf((v.current_midi - 60.0) / 18.0).clamp(0.2, 6.0)
                } else {
                    0.0
                };

                // 48-harmonic phase-locked additive synthesis
                let mut harm_sum = 0.0f32;
                let bright = self.brightness;
                for k in 0..NUM_HARMONICS {
                    v.cur_amps[k] += (v.target_amps[k] - v.cur_amps[k]) * amp_smooth;
                    let amp = v.cur_amps[k];
                    if amp < 1e-5 {
                        continue;
                    }
                    let kf = (k + 1) as f32;
                    let fk = if is_grand {
                        f0 * kf * (1.0 + inharm_b * kf * kf).sqrt()
                    } else {
                        f0 * kf
                    };
                    if fk >= nyq_hi {
                        break;
                    }
                    let nyq_taper = if fk > nyq_lo {
                        ((nyq_hi - fk) / (nyq_hi - nyq_lo)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    // Gentle spectral brightness tilt control
                    let tilt = if bright.abs() > 1e-3 {
                        (1.0 + bright * 0.035 * (kf - 1.0)).clamp(0.2, 2.2)
                    } else {
                        1.0
                    };
                    let ph = v.harm_phases[k] + fk * inv_sr;
                    v.harm_phases[k] = ph - ph.floor();
                    if is_grand {
                        // Authentic 3-string trichord unison beating + frequency-dependent post-table decay
                        let beat_hz = 0.28 + 0.14 * kf;
                        let trichord = 0.72 + 0.28 * ((v.age_s * beat_hz + kf * 0.41) * TAU).cos();
                        let post_t = (v.age_s - bank.frame_times[NUM_FRAMES - 1]).max(0.0);
                        let post_decay = if post_t > 0.0 {
                            (-post_t * (0.28 + 0.08 * kf)).exp()
                        } else {
                            1.0
                        };
                        harm_sum += amp * nyq_taper * tilt * trichord * post_decay
                            * (v.harm_phases[k] * TAU).sin();
                    } else if is_bowed {
                        // Formant-coupled wooden body vibrato + subtle Helmholtz stick-slip micro-shimmer
                        let fk_nom = f0_nom * kf;
                        let body_mod = if vib_semi.abs() > 1e-4 {
                            (wood_body_response(fk, is_violin)
                                / wood_body_response(fk_nom, is_violin))
                            .clamp(0.75, 1.35)
                        } else {
                            1.0
                        };
                        let bow_shimmer = if k >= 5 {
                            1.0 + 0.045 * ((v.age_s * (1.35 + 0.27 * kf) + kf * 0.37) * TAU).cos()
                        } else {
                            1.0
                        };
                        harm_sum += amp * nyq_taper * tilt * body_mod * bow_shimmer
                            * (v.harm_phases[k] * TAU).sin();
                    } else {
                        harm_sum += amp * nyq_taper * tilt * (v.harm_phases[k] * TAU).sin();
                    }
                }

                // Brassy conical-bore reed bite for Tenor Sax at mf/ff expression
                if is_sax {
                    let bite = ((dyn_norm - 0.32) / 0.68).clamp(0.0, 1.0);
                    if bite > 1e-3 {
                        let drive = 1.0 + 1.85 * bite;
                        // Asymmetric soft-reed edge adds brassy even+odd presence without harsh clipping
                        let sat = ((harm_sum * drive + 0.08 * bite * harm_sum * harm_sum).tanh())
                            / drive;
                        harm_sum = harm_sum * (1.0 - 0.42 * bite) + sat * (0.42 * bite);
                    }
                }

                // Real measured stochastic residual:
                // - Winds/Brass/Piano: 160 ms attack transient residual (0.0 during sustain)
                // - Bowed Strings (Violin/Cello): seamless continuously looping real wood-body-filtered
                //   bow-hair stochastic texture (zero synthetic white noise!)
                let mut res_s = 0.0f32;
                if v.res_active && self.attack_residual_gain > 1e-4 {
                    if is_bowed {
                        // Gentle bow-onset swell (22 ms) + continuous real bow-hair texture
                        let bow_res_env = (v.age_s / 0.024).clamp(0.0, 1.0);
                        res_s = bank.eval_attack_residual(v.current_midi, dyn_norm, v.res_pos)
                            * self.attack_residual_gain
                            * 0.58
                            * bow_res_env
                            * (0.40 + 0.60 * dyn_norm);
                        v.res_pos += res_step;
                        let loop_len = (ATTACK_RES_LEN - 360) as f32;
                        if v.res_pos >= loop_len {
                            v.res_pos -= loop_len;
                        }
                    } else {
                        res_s = bank.eval_attack_residual(v.current_midi, dyn_norm, v.res_pos)
                            * self.attack_residual_gain
                            * (0.45 + 0.55 * v.velocity);
                        v.res_pos += res_step;
                        if v.res_pos >= (ATTACK_RES_LEN - 1) as f32 {
                            v.res_active = false;
                        }
                    }
                }

                let dyn_gain = if is_poly {
                    0.22 + 0.78 * v.velocity
                } else {
                    0.20 + 0.85 * dyn_norm
                };
                let sample =
                    (harm_sum * vib_am + res_s) * dyn_gain * legato_gain * v.release_env;

                // Subtle stereo spread for polyphonic piano (bass left -> treble right)
                if is_poly {
                    let pan = ((v.current_midi - 60.0) / 36.0).clamp(-0.65, 0.65);
                    let gl = 0.707 * (1.0 - pan * 0.45);
                    let gr = 0.707 * (1.0 + pan * 0.45);
                    sum_l += sample * gl;
                    sum_r += sample * gr;
                } else {
                    sum_l += sample;
                    sum_r += sample;
                }
            }

            // Clean DC block + warm concert-hall ambience
            let dry_l = self.dc_l.process(sum_l);
            let dry_r = self.dc_r.process(sum_r);
            let (wet_l, wet_r) = self.space.process(0.5 * (dry_l + dry_r));
            let mix = self.room_mix;
            let g = self.master_gain * 0.85;
            out_l[i] = soft_limit((dry_l * (1.0 - mix * 0.35) + wet_l * mix) * g);
            out_r[i] = soft_limit((dry_r * (1.0 - mix * 0.35) + wet_r * mix) * g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_sms_v5_instruments_render_finite_clean_audio_zero_alloc() {
        for inst in SmsV5Instrument::ALL {
            let mut eng = SympSmsV5Engine::new(48_000.0, inst);
            let mut l = [0.0f32; 128];
            let mut r = [0.0f32; 128];
            let note = match inst {
                SmsV5Instrument::SoloCello => 48,
                SmsV5Instrument::TenorSax => 58,
                _ => 69,
            };
            let on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.82,
                },
            }];
            let mut energy = 0.0f32;
            crate::tests::assert_zero_allocs("sms_v5", || {
                eng.process(&on, &mut l, &mut r);
                for _ in 0..40 {
                    eng.process(&[], &mut l, &mut r);
                    for (&sl, &sr) in l.iter().zip(r.iter()) {
                        assert!(sl.is_finite() && sr.is_finite());
                        energy += sl * sl + sr * sr;
                    }
                }
            });
            assert!(energy > 0.1, "instrument {:?} was silent", inst);
        }
    }
}
