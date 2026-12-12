//! Project SYMP — Cinematic Granular & World Physical Modeling Engines.
//!
//! Two studio-grade, zero-external-dependency, zero-allocation-in-`process()`,
//! bit-deterministic pure-Rust engines:
//!
//! 1. [`SympCloudEngine`] — 36-Grain Real-Time Cloud / Pulse Granular Instrument
//!    with pre-rendered 4-second procedural acoustic sources (`BowedGlass`, `ChoirCloud`,
//!    `CelloHarmonics`), Gaussian windowing, Atmosphere XY Orbit LFO, per-voice Cytomic
//!    ZDF-SVF + PolyBLEP Sub (-1 oct) + ADSR, and Space & Tape FX (ADAA1 Tape Warmth,
//!    Stereo Dotted-1/4 Delay, Modulated Plate Reverb with Octave-Up Shimmer).
//!
//! 2. [`SympWorldEngine`] — Pure-DSP World Cinema Suite featuring 6 physical models
//!    (`Shakuhachi`, `Duduk`, `Erhu`, `Oud`, `KotoSitar`, `Cimbalom`), continuous
//!    D2/A2/D3 Tanpura Drone bed, mono legato glide & vibrato, and Temple Space FDN
//!    Reverb & Ping-Pong Echo.

use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, PolyBlepOsc, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::{soft_limit, FdnSpace};
use crate::waveguide::{FracDelayLine, LossFilter};

// ============================================================================
// Shared Envelope & Helper Utilities (Sample-Rate Invariant, Zero-Alloc)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct AdsrEnv {
    stage: EnvStage,
    level: f32,
}

impl AdsrEnv {
    const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    fn trigger(&mut self) {
        self.stage = EnvStage::Attack;
    }

    fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    fn next(&mut self, adsr: [f32; 4], sample_rate: f32) -> f32 {
        let sr = sample_rate.max(8000.0);
        let a_s = adsr[0].max(0.001);
        let d_s = adsr[1].max(0.002);
        let sus = adsr[2].clamp(0.0, 1.0);
        let r_s = adsr[3].max(0.004);

        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                let inc = 1.0 / (a_s * sr);
                self.level += inc;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
                self.level
            }
            EnvStage::Decay => {
                let coeff = 1.0 - (-4.6 / (d_s * sr)).exp();
                self.level += coeff * (sus - self.level);
                if (self.level - sus).abs() < 1e-4 {
                    self.level = sus;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Sustain => {
                let coeff = 1.0 - (-4.6 / (0.02 * sr)).exp();
                self.level += coeff * (sus - self.level);
                self.level
            }
            EnvStage::Release => {
                let coeff = 1.0 - (-4.6 / (r_s * sr)).exp();
                self.level += coeff * (0.0 - self.level);
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
                self.level
            }
        }
    }
}

#[inline]
fn next_unipolar(rng: &mut DetRng) -> f32 {
    0.5 * (rng.next_bipolar() + 1.0)
}

#[inline]
fn read_ring_linear(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
    let len = buf.len();
    if len < 4 {
        return 0.0;
    }
    let d = delay_samples.clamp(1.0, (len - 3) as f32);
    let fl = d.floor();
    let int_d = fl as usize;
    let frac = d - fl;
    let i0 = (write_idx + len - int_d) % len;
    let i1 = (i0 + len - 1) % len;
    buf[i0] + frac * (buf[i1] - buf[i0])
}

#[inline]
fn read_source_linear(buf: &[f32], pos: f32) -> f32 {
    let len = buf.len();
    if len < 2 {
        return 0.0;
    }
    let len_f = len as f32;
    let wrapped = pos.rem_euclid(len_f);
    let i0 = (wrapped as usize).min(len - 1);
    let i1 = if i0 + 1 < len { i0 + 1 } else { 0 };
    let frac = wrapped - (i0 as f32);
    buf[i0] + frac * (buf[i1] - buf[i0])
}

/// Truncated-pedestal Gaussian window on `u in [0, 1]`: exact 0 at edges, 1 at center.
#[inline]
fn gaussian_window(u: f32) -> f32 {
    let x = (u.clamp(0.0, 1.0) - 0.5) * 2.0;
    // sigma = 0.40 => edge = exp(-0.5 / 0.16) = exp(-3.125)
    const INV_TWO_SIGMA2: f32 = 3.125;
    const EDGE: f32 = 0.043936934; // exp(-3.125)
    const INV_NORM: f32 = 1.0 / (1.0 - EDGE);
    let g = (-INV_TWO_SIGMA2 * x * x).exp();
    ((g - EDGE) * INV_NORM).max(0.0)
}

// ============================================================================
// ENGINE 1: SympCloudEngine (Cinematic 36-Grain Granular Instrument)
// ============================================================================

/// Fixed grain pool capacity (zero heap allocation in `process()`).
pub const MAX_GRAINS: usize = 36;
const CLOUD_VOICES: usize = 6;
const SOURCE_DURATION_S: f32 = 4.0;
const SOURCE_REF_MIDI: f32 = 60.0; // C4 = 261.6256 Hz

/// Selectable 4-second procedural acoustic source buffer pre-rendered at `init()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudSource {
    BowedGlass,
    ChoirCloud,
    CelloHarmonics,
}

/// Complete preset configuration for [`SympCloudEngine`].
#[derive(Debug, Clone, Copy)]
pub struct CloudPreset {
    pub source: CloudSource,
    /// Base grain read position in `[0.0, 1.0]`.
    pub position: f32,
    /// Random position scatter in `[0.0, 1.0]`.
    pub spray: f32,
    /// Grain duration in milliseconds (`25.0..=450.0`).
    pub size_ms: f32,
    /// Grain spawn rate in grains/second (`4.0..=48.0`).
    pub density: f32,
    /// Continuous source traversal speed (`-1.0..=1.0`, 1.0 = real-time).
    pub scan: f32,
    /// Probability that a newly spawned grain plays in reverse (`0.0..=1.0`).
    pub reverse_prob: f32,
    /// Stereo pan spread per grain (`0.0..=1.0`).
    pub spread: f32,
    /// Octave-up shimmer grain probability/blend (`0.0..=1.0`).
    pub halo: f32,
    /// Pitch spray quantized to Oct & 5th (`0.0..=1.0`).
    pub pitch_spray: f32,
    /// `0.0` = organic jittered Cloud, `1.0` = steady rhythmic Pulse.
    pub pulse_regularity: f32,
    /// Atmosphere XY Orbit LFO frequency in Hz.
    pub orbit_rate_hz: f32,
    /// Atmosphere XY Orbit LFO depth (`0.0..=1.0`).
    pub orbit_depth: f32,
    /// Per-voice PolyBLEP -1 octave sub-oscillator level (`0.0..=1.0`).
    pub sub_level: f32,
    /// Per-voice Cytomic ZDF-SVF filter mode.
    pub filter_mode: SvfMode,
    /// Base filter cutoff in Hz.
    pub cutoff_hz: f32,
    /// Filter resonance Q (`0.5..=12.0`).
    pub resonance: f32,
    /// Per-voice amplitude ADSR `[attack_s, decay_s, sustain, release_s]`.
    pub amp_adsr: [f32; 4],
    /// Tape ADAA1 warmth drive (`1.0..=4.0`).
    pub tape_drive: f32,
    /// Stereo Dotted-1/4 Delay wet mix (`0.0..=1.0`).
    pub delay_mix: f32,
    /// Tempo BPM for Dotted-1/4 Delay (`60.0..=180.0`).
    pub delay_bpm: f32,
    /// Delay feedback (`0.0..=0.82`).
    pub delay_feedback: f32,
    /// Modulated Plate Reverb wet mix (`0.0..=1.0`).
    pub plate_mix: f32,
    /// Plate Reverb size (`0.0..=1.0`).
    pub plate_size: f32,
    /// Plate Reverb HF damping (`0.0..=1.0`).
    pub plate_damp: f32,
    /// Octave-Up Shimmer feedback into Plate Reverb (`0.0..=0.65`).
    pub shimmer_mix: f32,
}

impl CloudPreset {
    /// Ethereal bowed crystal glass cathedral with octave-up halo & shimmer plate.
    pub fn glass_cathedral() -> Self {
        Self {
            source: CloudSource::BowedGlass,
            position: 0.28,
            spray: 0.24,
            size_ms: 175.0,
            density: 22.0,
            scan: 0.18,
            reverse_prob: 0.22,
            spread: 0.85,
            halo: 0.36,
            pitch_spray: 0.28,
            pulse_regularity: 0.15,
            orbit_rate_hz: 0.11,
            orbit_depth: 0.65,
            sub_level: 0.24,
            filter_mode: SvfMode::Lp12,
            cutoff_hz: 5200.0,
            resonance: 1.15,
            amp_adsr: [0.35, 0.80, 0.84, 1.40],
            tape_drive: 1.25,
            delay_mix: 0.28,
            delay_bpm: 112.0,
            delay_feedback: 0.44,
            plate_mix: 0.48,
            plate_size: 0.86,
            plate_damp: 0.28,
            shimmer_mix: 0.34,
        }
    }

    /// Deep cinematic cello-harmonic cloud with moody Dark↔Bloom orbit & tape warmth.
    pub fn dark_orbit() -> Self {
        Self {
            source: CloudSource::CelloHarmonics,
            position: 0.42,
            spray: 0.32,
            size_ms: 230.0,
            density: 18.0,
            scan: -0.14,
            reverse_prob: 0.38,
            spread: 0.78,
            halo: 0.18,
            pitch_spray: 0.20,
            pulse_regularity: 0.22,
            orbit_rate_hz: 0.085,
            orbit_depth: 0.82,
            sub_level: 0.42,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 1650.0,
            resonance: 1.85,
            amp_adsr: [0.55, 1.10, 0.80, 1.65],
            tape_drive: 1.75,
            delay_mix: 0.32,
            delay_bpm: 96.0,
            delay_feedback: 0.50,
            plate_mix: 0.52,
            plate_size: 0.90,
            plate_damp: 0.52,
            shimmer_mix: 0.22,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Grain {
    active: bool,
    voice_idx: u8,
    age: u64,
    read_pos: f32,
    read_inc: f32,
    phase: f32,
    phase_inc: f32,
    gain_l: f32,
    gain_r: f32,
}

impl Grain {
    const fn inactive() -> Self {
        Self {
            active: false,
            voice_idx: 0,
            age: 0,
            read_pos: 0.0,
            read_inc: 1.0,
            phase: 0.0,
            phase_inc: 0.001,
            gain_l: 0.0,
            gain_r: 0.0,
        }
    }
}

#[derive(Clone)]
struct CloudVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    amp_env: AdsrEnv,
    sub_osc: PolyBlepOsc,
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    spawn_accum: f32,
    next_spawn_period: f32,
    scan_offset: f32,
}

impl CloudVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            amp_env: AdsrEnv::new(),
            sub_osc: PolyBlepOsc::new(),
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
            dc_l: SrDcBlocker::new(sample_rate, 18.0),
            dc_r: SrDcBlocker::new(sample_rate, 18.0),
            spawn_accum: 1.0,
            next_spawn_period: 1.0,
            scan_offset: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc_l.set_sample_rate(sample_rate, 18.0);
        self.dc_r.set_sample_rate(sample_rate, 18.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.amp_env.reset();
        self.sub_osc.reset();
        self.svf_l.clear();
        self.svf_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.spawn_accum = 1.0;
        self.next_spawn_period = 1.0;
        self.scan_offset = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.amp_env.trigger();
        self.spawn_accum = 1.0; // spawn immediately on note-on
        self.next_spawn_period = 1.0;
        self.scan_offset = 0.0;
    }

    fn note_off(&mut self) {
        self.amp_env.release();
    }
}

/// Zero-alloc dual-windowed Hann octave-up pitch shifter (+12 semitones) for Shimmer Plate.
#[derive(Clone)]
struct OctaveShimmerShifter {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
    phase: f32,
    window_samples: f32,
    lp_l: f32,
    lp_r: f32,
    lp_coeff: f32,
}

impl OctaveShimmerShifter {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let max_len = ((0.18 * sr) as usize).max(1024);
        let win = (0.068 * sr).clamp(256.0, (max_len - 16) as f32);
        let lp_coeff = (-TAU * 6500.0 / sr).exp().clamp(0.05, 0.98);
        Self {
            buf_l: vec![0.0; max_len],
            buf_r: vec![0.0; max_len],
            write_idx: 0,
            phase: 0.0,
            window_samples: win,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_coeff,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.phase = 0.0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        // Reading backward at speed 1.0 relative to write head => +1 octave (2.0x playback)
        let p_a = self.phase;
        let p_b = if p_a >= 0.5 { p_a - 0.5 } else { p_a + 0.5 };

        let d_a = 4.0 + (1.0 - p_a) * self.window_samples;
        let d_b = 4.0 + (1.0 - p_b) * self.window_samples;

        let w_a = 0.5 * (1.0 - (p_a * TAU).cos());
        let w_b = 0.5 * (1.0 - (p_b * TAU).cos());

        let sl = read_ring_linear(&self.buf_l, self.write_idx, d_a) * w_a
            + read_ring_linear(&self.buf_l, self.write_idx, d_b) * w_b;
        let sr = read_ring_linear(&self.buf_r, self.write_idx, d_a) * w_a
            + read_ring_linear(&self.buf_r, self.write_idx, d_b) * w_b;

        self.write_idx += 1;
        if self.write_idx >= self.buf_l.len() {
            self.write_idx = 0;
        }
        self.phase += 1.0 / self.window_samples;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        // Gentle HF smoothing so shimmer stays silky
        self.lp_l = (1.0 - self.lp_coeff) * sl + self.lp_coeff * self.lp_l;
        self.lp_r = (1.0 - self.lp_coeff) * sr + self.lp_coeff * self.lp_r;
        (self.lp_l, self.lp_r)
    }
}

/// Space & Tape FX chain: ADAA1 Tape Warmth -> Stereo Dotted-1/4 Delay -> Shimmer Plate Reverb.
#[derive(Clone)]
struct CloudFxChain {
    sample_rate: f32,
    tape_l: Adaa1Tanh,
    tape_r: Adaa1Tanh,
    tape_lp_l: f32,
    tape_lp_r: f32,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_idx: usize,
    delay_lp_l: f32,
    delay_lp_r: f32,
    plate: Box<PlateReverb>,
    shimmer: OctaveShimmerShifter,
    shimmer_fb_l: f32,
    shimmer_fb_r: f32,
}

impl CloudFxChain {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        // Up to 2.2 seconds stereo delay at current sample rate
        let max_delay = ((2.2 * sr) as usize).max(2048);
        Self {
            sample_rate: sr,
            tape_l: Adaa1Tanh::new(),
            tape_r: Adaa1Tanh::new(),
            tape_lp_l: 0.0,
            tape_lp_r: 0.0,
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            delay_l: vec![0.0; max_delay],
            delay_r: vec![0.0; max_delay],
            delay_idx: 0,
            delay_lp_l: 0.0,
            delay_lp_r: 0.0,
            plate: Box::new(PlateReverb::new(sr)),
            shimmer: OctaveShimmerShifter::new(sr),
            shimmer_fb_l: 0.0,
            shimmer_fb_r: 0.0,
        }
    }

    fn clear(&mut self) {
        self.tape_l.clear();
        self.tape_r.clear();
        self.tape_lp_l = 0.0;
        self.tape_lp_r = 0.0;
        self.dc_l.clear();
        self.dc_r.clear();
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_idx = 0;
        self.delay_lp_l = 0.0;
        self.delay_lp_r = 0.0;
        self.plate.clear();
        self.shimmer.clear();
        self.shimmer_fb_l = 0.0;
        self.shimmer_fb_r = 0.0;
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        tape_drive: f32,
        delay_mix: f32,
        delay_bpm: f32,
        delay_fb: f32,
        plate_mix: f32,
        plate_size: f32,
        plate_damp: f32,
        shimmer_mix: f32,
    ) -> (f32, f32) {
        // 1. Tape ADAA1 warmth + gentle analog HF softening
        let drv = tape_drive.clamp(1.0, 4.5);
        let inv_g = 1.0 / drv.sqrt();
        let tl = self.dc_l.process(self.tape_l.process(in_l * drv) * inv_g);
        let tr = self.dc_r.process(self.tape_r.process(in_r * drv) * inv_g);

        let tape_a = (-TAU * 10_500.0 / self.sample_rate).exp().clamp(0.02, 0.95);
        self.tape_lp_l = (1.0 - tape_a) * tl + tape_a * self.tape_lp_l;
        self.tape_lp_r = (1.0 - tape_a) * tr + tape_a * self.tape_lp_r;
        let mut l = self.tape_lp_l;
        let mut r = self.tape_lp_r;

        // 2. Stereo Dotted-1/4 Delay (L = dotted-1/4, R = 1/4 for wide rhythmic bounce)
        let bpm = delay_bpm.clamp(50.0, 200.0);
        let quarter_s = 60.0 / bpm;
        let dotted_quarter_s = quarter_s * 1.5;
        let max_d = (self.delay_l.len().saturating_sub(4)) as f32;
        let d_samps_l = (dotted_quarter_s * self.sample_rate).clamp(16.0, max_d);
        let d_samps_r = (quarter_s * self.sample_rate).clamp(16.0, max_d);

        let dl_raw = read_ring_linear(&self.delay_l, self.delay_idx, d_samps_l);
        let dr_raw = read_ring_linear(&self.delay_r, self.delay_idx, d_samps_r);

        let d_damp = (-TAU * 4200.0 / self.sample_rate).exp().clamp(0.05, 0.96);
        self.delay_lp_l = (1.0 - d_damp) * dl_raw + d_damp * self.delay_lp_l;
        self.delay_lp_r = (1.0 - d_damp) * dr_raw + d_damp * self.delay_lp_r;

        let fb = delay_fb.clamp(0.0, 0.78);
        self.delay_l[self.delay_idx] = l + self.delay_lp_r * fb;
        self.delay_r[self.delay_idx] = r + self.delay_lp_l * fb;
        self.delay_idx += 1;
        if self.delay_idx >= self.delay_l.len() {
            self.delay_idx = 0;
        }

        let dm = delay_mix.clamp(0.0, 1.0);
        l += self.delay_lp_l * dm;
        r += self.delay_lp_r * dm;

        // 3. Modulated Plate Reverb with Octave-Up Shimmer feedback
        let sm = shimmer_mix.clamp(0.0, 0.65);
        let plate_in_l = l + self.shimmer_fb_l * sm;
        let plate_in_r = r + self.shimmer_fb_r * sm;
        let (pl, pr) = self.plate.process(plate_in_l, plate_in_r, plate_size, plate_damp);

        let (sh_l, sh_r) = self.shimmer.process(pl, pr);
        // Soft-clamp shimmer feedback so cathedral tail blooms without runaway
        self.shimmer_fb_l = (sh_l * 0.58).tanh();
        self.shimmer_fb_r = (sh_r * 0.58).tanh();

        let pm = plate_mix.clamp(0.0, 1.0);
        let out_l = l * (1.0 - 0.38 * pm) + pl * pm;
        let out_r = r * (1.0 - 0.38 * pm) + pr * pm;

        (soft_limit(out_l), soft_limit(out_r))
    }
}

/// Cinematic 36-Grain Granular Instrument (`SympCloudEngine`).
///
/// Pre-renders a 4-second stereo procedural acoustic source buffer at `init()`,
/// then runs a fixed `[Grain; 36]` Gaussian-windowed cloud/pulse engine with
/// Atmosphere XY Orbit LFO, per-voice Cytomic SVF + PolyBLEP Sub + ADSR, and
/// Tape + Dotted-1/4 Delay + Shimmer Plate Reverb.
#[derive(Clone)]
pub struct SympCloudEngine {
    sample_rate: f32,
    preset: CloudPreset,
    source_l: Vec<f32>,
    source_r: Vec<f32>,
    grains: [Grain; MAX_GRAINS],
    voices: [CloudVoice; CLOUD_VOICES],
    voice_age_counter: u64,
    grain_age_counter: u64,
    rng: DetRng,
    orbit_phase_x: f32,
    orbit_phase_y: f32,
    xy_bias_x: Smoother,
    xy_bias_y: Smoother,
    pos_smoother: Smoother,
    cutoff_smoother: Smoother,
    pitch_bend_semi: f32,
    fx: CloudFxChain,
    master_gain: f32,
}

impl SympCloudEngine {
    /// Construct and initialize `SympCloudEngine` (pre-renders 4s acoustic source buffer).
    pub fn new(sample_rate: f32, preset: CloudPreset) -> Self {
        let sr = sample_rate.max(8000.0);
        let src_len = ((SOURCE_DURATION_S * sr) as usize).max(1024);
        let mut engine = Self {
            sample_rate: sr,
            preset,
            source_l: vec![0.0; src_len],
            source_r: vec![0.0; src_len],
            grains: [Grain::inactive(); MAX_GRAINS],
            voices: core::array::from_fn(|_| CloudVoice::new(sr)),
            voice_age_counter: 0,
            grain_age_counter: 0,
            rng: DetRng::new(0x57A7_A62A_1001_CAFE),
            orbit_phase_x: 0.0,
            orbit_phase_y: 0.25, // quadrature start for circular XY orbit
            xy_bias_x: Smoother::new(0.0, 25.0, sr),
            xy_bias_y: Smoother::new(0.0, 25.0, sr),
            pos_smoother: Smoother::new(preset.position, 18.0, sr),
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 15.0, sr),
            pitch_bend_semi: 0.0,
            fx: CloudFxChain::new(sr),
            master_gain: 0.90,
        };
        engine.init();
        engine
    }

    /// Pre-render the 4-second procedural stereo acoustic source buffer (deterministic, zero external files).
    pub fn init(&mut self) {
        let len = self.source_l.len();
        if len == 0 {
            return;
        }
        let sr = self.sample_rate;
        let f0 = midi_note_to_hz(SOURCE_REF_MIDI);
        let mut rng = DetRng::new(0xB0ED_61A5_5002_1337 ^ (self.preset.source as u64));

        match self.preset.source {
            CloudSource::BowedGlass => {
                // Crystalline glass harmonica / crystal singing bowls: pure harmonics + gentle beating
                const RATIOS: [f32; 8] = [1.0, 1.5, 2.0, 2.998, 4.003, 5.01, 6.0, 8.01];
                const AMPS: [f32; 8] = [0.48, 0.16, 0.28, 0.15, 0.10, 0.06, 0.04, 0.025];
                let mut phases_l = [0.0_f32; 8];
                let mut phases_r = [0.0_f32; 8];
                let mut breath_svf = CytomicSvf::new();

                for i in 0..len {
                    let t = i as f32 / sr;
                    let u = i as f32 / len as f32;
                    let swell = 0.72 + 0.28 * (u * TAU).sin();
                    let mut sl = 0.0_f32;
                    let mut sr_val = 0.0_f32;

                    for h in 0..8 {
                        let freq = f0 * RATIOS[h];
                        if freq >= sr * 0.44 {
                            continue;
                        }
                        let det = 1.0 + 0.0009 * (h as f32 - 3.5);
                        let drift = 1.0 + 0.0012 * (t * (0.35 + 0.17 * h as f32) * TAU).sin();
                        phases_l[h] = (phases_l[h] + (freq * drift) / sr).fract();
                        phases_r[h] = (phases_r[h] + (freq * det * drift) / sr).fract();
                        let mod_amp = AMPS[h] * (0.78 + 0.22 * (t * (0.45 + 0.23 * h as f32) * TAU).cos());
                        sl += (phases_l[h] * TAU).sin() * mod_amp;
                        sr_val += (phases_r[h] * TAU).sin() * mod_amp;
                    }

                    // Delicate finger-rim shimmer noise
                    let shimmer_n = breath_svf.process(
                        rng.next_bipolar(),
                        3400.0 + 900.0 * (u * TAU).sin(),
                        4.5,
                        SvfMode::Bp12,
                        sr,
                    ) * 0.045;
                    self.source_l[i] = (sl + shimmer_n) * swell;
                    self.source_r[i] = (sr_val - shimmer_n * 0.8) * swell;
                }
            }
            CloudSource::ChoirCloud => {
                // Lush cathedral vowel choir morphing smoothly between "Oo" and "Ah" over 4 seconds
                const DETUNES: [f32; 5] = [-11.0, -5.0, 0.0, 5.5, 11.5]; // cents
                let mut phases = [0.0_f32; 5];
                let mut f1_l = CytomicSvf::new();
                let mut f2_l = CytomicSvf::new();
                let mut f3_l = CytomicSvf::new();
                let mut f1_r = CytomicSvf::new();
                let mut f2_r = CytomicSvf::new();
                let mut f3_r = CytomicSvf::new();

                for i in 0..len {
                    let t = i as f32 / sr;
                    let u = i as f32 / len as f32;
                    let morph = 0.5 - 0.5 * (u * TAU).cos(); // 0 (Oo) -> 1 (Ah) -> 0 (Oo)

                    let mut exc_l = 0.0_f32;
                    let mut exc_r = 0.0_f32;
                    for v in 0..5 {
                        let vib = 0.14 * (t * (4.8 + 0.35 * v as f32) * TAU + v as f32).sin();
                        let freq = midi_note_to_hz(SOURCE_REF_MIDI + (DETUNES[v] / 100.0) + vib);
                        phases[v] = (phases[v] + freq / sr).fract();
                        let p = phases[v];
                        // Band-limited warm glottal-like harmonic cluster (harmonics 1..6)
                        let s = (p * TAU).sin() * 0.55
                            + (p * 2.0 * TAU).sin() * 0.38
                            + (p * 3.0 * TAU).sin() * 0.24
                            + (p * 4.0 * TAU).sin() * 0.15
                            + (p * 5.0 * TAU).sin() * 0.09
                            + (p * 6.0 * TAU).sin() * 0.05;
                        let pan = (v as f32 - 2.0) * 0.42;
                        exc_l += s * (0.5 * (1.0 - pan)).sqrt() * 0.32;
                        exc_r += s * (0.5 * (1.0 + pan)).sqrt() * 0.32;
                    }

                    let air = rng.next_bipolar() * 0.04;
                    let c1 = 360.0 + 380.0 * morph; // Oo(360) -> Ah(740)
                    let c2 = 820.0 + 460.0 * morph; // Oo(820) -> Ah(1280)
                    let c3 = 2350.0 + 320.0 * morph;

                    let yl = f1_l.process(exc_l + air, c1, 3.8, SvfMode::Bp12, sr) * 1.15
                        + f2_l.process(exc_l + air, c2, 4.5, SvfMode::Bp12, sr) * 0.85
                        + f3_l.process(exc_l + air, c3, 5.2, SvfMode::Bp12, sr) * 0.40;
                    let yr = f1_r.process(exc_r - air, c1 * 1.02, 3.8, SvfMode::Bp12, sr) * 1.15
                        + f2_r.process(exc_r - air, c2 * 0.98, 4.5, SvfMode::Bp12, sr) * 0.85
                        + f3_r.process(exc_r - air, c3 * 1.01, 5.2, SvfMode::Bp12, sr) * 0.40;

                    self.source_l[i] = yl;
                    self.source_r[i] = yr;
                }
            }
            CloudSource::CelloHarmonics => {
                // Rich bowed cello natural harmonics + warm fifths with woody body resonance
                const RATIOS: [f32; 9] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
                const AMPS: [f32; 9] = [0.22, 0.45, 0.20, 0.30, 0.22, 0.14, 0.09, 0.06, 0.035];
                let mut ph_l = [0.0_f32; 9];
                let mut ph_r = [0.0_f32; 9];
                let mut body_l = CytomicSvf::new();
                let mut body_r = CytomicSvf::new();
                let mut rosin_svf = CytomicSvf::new();

                for i in 0..len {
                    let t = i as f32 / sr;
                    let u = i as f32 / len as f32;
                    let bow_swell = 0.65 + 0.35 * (u * TAU - 0.8).sin();
                    let vib = 0.0035 * (t * 5.2 * TAU).sin();
                    let mut sl = 0.0_f32;
                    let mut sr_val = 0.0_f32;

                    for h in 0..9 {
                        let freq = f0 * RATIOS[h] * (1.0 + vib);
                        if freq >= sr * 0.44 {
                            continue;
                        }
                        let det = 1.0 + 0.0014 * ((h as f32) * 0.7 - 2.0);
                        ph_l[h] = (ph_l[h] + freq / sr).fract();
                        ph_r[h] = (ph_r[h] + (freq * det) / sr).fract();
                        let tilt = 0.75 + 0.25 * (t * (0.28 + 0.14 * h as f32) * TAU).sin();
                        sl += (ph_l[h] * TAU).sin() * AMPS[h] * tilt;
                        sr_val += (ph_r[h] * TAU).sin() * AMPS[h] * tilt;
                    }

                    let rosin = rosin_svf.process(rng.next_bipolar(), 2200.0, 2.4, SvfMode::Bp12, sr) * 0.06;
                    let wl = sl + rosin + body_l.process(sl, 240.0, 2.5, SvfMode::Bp12, sr) * 0.45;
                    let wr = sr_val - rosin * 0.7 + body_r.process(sr_val, 440.0, 2.6, SvfMode::Bp12, sr) * 0.45;
                    self.source_l[i] = wl * bow_swell;
                    self.source_r[i] = wr * bow_swell;
                }
            }
        }

        // Seamless loop crossfade over last 64 ms + peak normalization to 0.85
        let xfade = ((0.064 * sr) as usize).min(len / 8).max(16);
        for i in 0..xfade {
            let a = i as f32 / xfade as f32;
            let tail_idx = len - xfade + i;
            let w_start = (a * PI * 0.5).sin();
            let w_end = (a * PI * 0.5).cos();
            self.source_l[tail_idx] = self.source_l[tail_idx] * w_end + self.source_l[i] * w_start;
            self.source_r[tail_idx] = self.source_r[tail_idx] * w_end + self.source_r[i] * w_start;
        }

        let mut peak = 1e-6_f32;
        for (&l, &r) in self.source_l.iter().zip(self.source_r.iter()) {
            peak = peak.max(l.abs()).max(r.abs());
        }
        let norm = 0.85 / peak;
        for s in &mut self.source_l {
            *s *= norm;
        }
        for s in &mut self.source_r {
            *s *= norm;
        }
    }

    /// Update preset; re-renders source buffer if the `CloudSource` kind changed.
    pub fn set_preset(&mut self, preset: CloudPreset) {
        let source_changed = self.preset.source != preset.source;
        self.preset = preset;
        self.pos_smoother.set_target(preset.position.clamp(0.0, 1.0));
        self.cutoff_smoother.set_target(preset.cutoff_hz.clamp(40.0, self.sample_rate * 0.42));
        if source_changed {
            self.init();
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 1.0 {
            return;
        }
        self.sample_rate = sr;
        let src_len = ((SOURCE_DURATION_S * sr) as usize).max(1024);
        self.source_l.resize(src_len, 0.0);
        self.source_r.resize(src_len, 0.0);
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        self.xy_bias_x.set_time_ms(25.0, sr);
        self.xy_bias_y.set_time_ms(25.0, sr);
        self.pos_smoother.set_time_ms(18.0, sr);
        self.cutoff_smoother.set_time_ms(15.0, sr);
        self.fx = CloudFxChain::new(sr);
        self.init();
    }

    /// Set manual Atmosphere XY bias (`x`: Still↔Motion, `y`: Dark↔Bloom, each in `-1.0..=1.0`).
    pub fn set_atmosphere_xy(&mut self, x: f32, y: f32) {
        self.xy_bias_x.set_target(x.clamp(-1.0, 1.0));
        self.xy_bias_y.set_target(y.clamp(-1.0, 1.0));
    }

    pub fn set_position(&mut self, pos: f32) {
        let clamped = pos.clamp(0.0, 1.0);
        self.preset.position = clamped;
        self.pos_smoother.set_target(clamped);
    }

    pub fn set_cutoff_hz(&mut self, hz: f32) {
        let clamped = hz.clamp(40.0, 18_000.0);
        self.preset.cutoff_hz = clamped;
        self.cutoff_smoother.set_target(clamped.min(self.sample_rate * 0.42));
    }

    pub fn reset(&mut self) {
        for g in &mut self.grains {
            *g = Grain::inactive();
        }
        for v in &mut self.voices {
            v.clear();
        }
        self.fx.clear();
        self.pitch_bend_semi = 0.0;
    }

    pub fn active_grain_count(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter += 1;
                let age = self.voice_age_counter;
                let mut slot = 0usize;
                let mut oldest_age = u64::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    if v.age < oldest_age {
                        oldest_age = v.age;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.note_off();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.xy_bias_x.set_target(v * 2.0 - 1.0), // Mod wheel -> Still↔Motion
                    11 => self.xy_bias_y.set_target(v * 2.0 - 1.0), // Expression -> Dark↔Bloom
                    74 => {
                        let hz = 120.0 * (12_000.0 / 120.0_f32).powf(v);
                        self.set_cutoff_hz(hz);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn spawn_grain(
        &mut self,
        voice_idx: usize,
        note: u8,
        base_pos: f32,
        scan_offset: f32,
        orbit_x: f32,
        orbit_y: f32,
    ) {
        // Pick free grain slot or steal oldest grain
        let mut slot = 0usize;
        let mut oldest_age = u64::MAX;
        for (i, g) in self.grains.iter().enumerate() {
            if !g.active {
                slot = i;
                break;
            }
            if g.age < oldest_age {
                oldest_age = g.age;
                slot = i;
            }
        }
        self.grain_age_counter += 1;

        let src_len = self.source_l.len().max(1) as f32;
        let eff_spray = (self.preset.spray + 0.18 * orbit_x).clamp(0.0, 1.0);
        let scatter = self.rng.next_bipolar() * eff_spray * 0.25;
        let norm_pos = (base_pos + scan_offset + scatter).rem_euclid(1.0);
        let read_pos = norm_pos * src_len;

        // Pitch: base note + pitch bend + quantized Oct & 5th pitch spray + Halo (+12 st)
        let mut semi_offset = 0.0_f32;
        if next_unipolar(&mut self.rng) < self.preset.pitch_spray {
            const INTERVALS: [f32; 5] = [0.0, 7.0, 12.0, -12.0, 19.0];
            let idx = (self.rng.next_u32() as usize) % INTERVALS.len();
            semi_offset += INTERVALS[idx];
        }
        let eff_halo = (self.preset.halo + 0.20 * orbit_y).clamp(0.0, 1.0);
        let is_halo = next_unipolar(&mut self.rng) < eff_halo;
        if is_halo {
            semi_offset += 12.0;
        }

        let pitch_ratio = 2.0_f32.powf((note as f32 - SOURCE_REF_MIDI + self.pitch_bend_semi + semi_offset) / 12.0);
        let is_rev = next_unipolar(&mut self.rng) < self.preset.reverse_prob;
        let read_inc = if is_rev { -pitch_ratio } else { pitch_ratio };

        let dur_ms = (self.preset.size_ms * (0.85 + 0.30 * next_unipolar(&mut self.rng))).clamp(20.0, 600.0);
        let dur_samps = (dur_ms * 0.001 * self.sample_rate).max(64.0);
        let phase_inc = 1.0 / dur_samps;

        let pan = (self.rng.next_bipolar() * self.preset.spread).clamp(-1.0, 1.0);
        let halo_trim = if is_halo { 0.62 } else { 1.0 };
        let gain_l = (0.5 * (1.0 - pan)).sqrt() * halo_trim;
        let gain_r = (0.5 * (1.0 + pan)).sqrt() * halo_trim;

        self.grains[slot] = Grain {
            active: true,
            voice_idx: voice_idx as u8,
            age: self.grain_age_counter,
            read_pos,
            read_inc,
            phase: 0.0,
            phase_inc,
            gain_l,
            gain_r,
        };
    }

    /// Zero-allocation, sample-accurate polyphonic 36-grain rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }

        let sr = self.sample_rate;
        let src_len_f = self.source_l.len().max(1) as f32;
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            // Atmosphere XY Orbit LFO (Lissajous 1 : 1.37 ratio so it never feels static)
            let rate = self.preset.orbit_rate_hz.clamp(0.01, 4.0);
            self.orbit_phase_x += rate / sr;
            if self.orbit_phase_x >= 1.0 {
                self.orbit_phase_x -= 1.0;
            }
            self.orbit_phase_y += (rate * 1.37) / sr;
            if self.orbit_phase_y >= 1.0 {
                self.orbit_phase_y -= 1.0;
            }

            let bx = self.xy_bias_x.next();
            let by = self.xy_bias_y.next();
            let orbit_x = (bx + (self.orbit_phase_x * TAU).sin() * self.preset.orbit_depth).clamp(-1.0, 1.0);
            let orbit_y = (by + (self.orbit_phase_y * TAU).sin() * self.preset.orbit_depth).clamp(-1.0, 1.0);

            let base_pos = self.pos_smoother.next();
            let base_cutoff = self.cutoff_smoother.next();

            // Effective grain density modulated by Atmosphere X (Still <-> Motion)
            let eff_density = (self.preset.density * (1.0 + 0.45 * orbit_x)).clamp(3.0, 56.0);
            let eff_scan = self.preset.scan * (1.0 + 0.40 * orbit_x);
            let scan_inc = eff_scan / src_len_f;

            // 1. Advance voice spawn timers & spawn grains into the fixed [Grain; 36] pool
            for v_idx in 0..CLOUD_VOICES {
                if !self.voices[v_idx].active {
                    continue;
                }
                self.voices[v_idx].scan_offset = (self.voices[v_idx].scan_offset + scan_inc).rem_euclid(1.0);
                self.voices[v_idx].spawn_accum += eff_density / sr;
                if self.voices[v_idx].spawn_accum >= self.voices[v_idx].next_spawn_period {
                    self.voices[v_idx].spawn_accum = 0.0;
                    let jitter_amt = 1.0 - self.preset.pulse_regularity.clamp(0.0, 1.0);
                    self.voices[v_idx].next_spawn_period =
                        (1.0 + self.rng.next_bipolar() * 0.45 * jitter_amt).max(0.25);
                    let note = self.voices[v_idx].note;
                    let scan_off = self.voices[v_idx].scan_offset;
                    self.spawn_grain(v_idx, note, base_pos, scan_off, orbit_x, orbit_y);
                }
            }

            // 2. Render all active grains in the 36-grain pool into per-voice accumulators
            let mut voice_l = [0.0_f32; CLOUD_VOICES];
            let mut voice_r = [0.0_f32; CLOUD_VOICES];

            for g in &mut self.grains {
                if !g.active {
                    continue;
                }
                let win = gaussian_window(g.phase);
                let sl = read_source_linear(&self.source_l, g.read_pos);
                let sr_s = read_source_linear(&self.source_r, g.read_pos);
                let v_idx = (g.voice_idx as usize).min(CLOUD_VOICES - 1);
                voice_l[v_idx] += sl * win * g.gain_l;
                voice_r[v_idx] += sr_s * win * g.gain_r;

                g.read_pos += g.read_inc;
                if g.read_pos >= src_len_f {
                    g.read_pos -= src_len_f;
                } else if g.read_pos < 0.0 {
                    g.read_pos += src_len_f;
                }
                g.phase += g.phase_inc;
                if g.phase >= 1.0 {
                    g.active = false;
                }
            }

            // 3. Per-voice Sub Oscillator (-1 oct) + Cytomic ZDF-SVF + ADSR
            // Normalize grain cloud gain smoothly by sqrt(expected overlap)
            let overlap = (eff_density * self.preset.size_ms * 0.001).clamp(1.0, 16.0);
            let grain_norm = 0.58 / overlap.sqrt();
            let bloom_cutoff_mul = 2.0_f32.powf(orbit_y * 1.15);

            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;

            for v_idx in 0..CLOUD_VOICES {
                let v = &mut self.voices[v_idx];
                if !v.active {
                    continue;
                }
                let amp = v.amp_env.next(self.preset.amp_adsr, sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }

                let freq = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
                let sub = v.sub_osc.next_sine(freq * 0.5, sr) * self.preset.sub_level * 0.55;

                let vl = voice_l[v_idx] * grain_norm + sub;
                let vr = voice_r[v_idx] * grain_norm + sub;

                let fc = (base_cutoff * bloom_cutoff_mul * (0.65 + 0.55 * v.velocity))
                    .clamp(60.0, sr * 0.42);
                let fl = v.svf_l.process(vl, fc, self.preset.resonance, self.preset.filter_mode, sr);
                let fr = v.svf_r.process(vr, fc, self.preset.resonance, self.preset.filter_mode, sr);

                let dl = v.dc_l.process(fl);
                let dr = v.dc_r.process(fr);

                let g = amp * v.velocity * 0.55;
                mix_l += dl * g;
                mix_r += dr * g;
            }

            // 4. Space & Tape FX (Tape ADAA1 -> Dotted-1/4 Delay -> Shimmer Plate Reverb)
            let eff_shimmer = (self.preset.shimmer_mix * (1.0 + 0.35 * orbit_y)).clamp(0.0, 0.65);
            let (fx_l, fx_r) = self.fx.process(
                mix_l,
                mix_r,
                self.preset.tape_drive,
                self.preset.delay_mix,
                self.preset.delay_bpm,
                self.preset.delay_feedback,
                self.preset.plate_mix,
                self.preset.plate_size,
                self.preset.plate_damp,
                eff_shimmer,
            );
            let mg = self.master_gain * 1.11;
            out_l[i] = soft_limit(fx_l * mg);
            out_r[i] = soft_limit(fx_r * mg);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// ENGINE 2: SympWorldEngine (Pure-DSP World Cinema Suite — 6 Physical Models)
// ============================================================================

const WORLD_VOICES: usize = 6;
const SYMPATHETIC_COUNT: usize = 4;

/// Selectable physical model for [`SympWorldEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldInstrument {
    /// Japanese end-blown bamboo flute (breath jet + Muraiki overblow chiff + bore waveguide).
    Shakuhachi,
    /// Armenian double-reed apricot-wood flute (hollow reedy waveguide + warm wood formants).
    Duduk,
    /// Chinese 2-string bowed spike fiddle (stick-slip bow + nasal snakeskin resonator).
    Erhu,
    /// Levant fretless plucked lute (woody risha pluck + rosewood bowl resonances).
    Oud,
    /// Kyoto/India plucked string with Jawari buzzing bridge + shimmering sympathetic strings.
    KotoSitar,
    /// Eastern European hammered dulcimer (metallic dual-string struck transient + harp sustain).
    Cimbalom,
}

/// Complete preset configuration for [`SympWorldEngine`].
#[derive(Debug, Clone, Copy)]
pub struct WorldPreset {
    pub instrument: WorldInstrument,
    /// Mono legato portamento mode (true for wind/bowed, false for polyphonic plucked/struck).
    pub legato: bool,
    /// Portamento glide time in milliseconds.
    pub glide_ms: f32,
    /// Expressive vibrato LFO rate in Hz.
    pub vibrato_rate_hz: f32,
    /// Expressive vibrato depth in semitones.
    pub vibrato_depth_semi: f32,
    /// Vibrato onset ramp time in seconds.
    pub vibrato_delay_s: f32,
    /// Timbral brightness (`0.0..=1.0`).
    pub brightness: f32,
    /// Breath chiff / bow grit / pluck hardness (`0.0..=1.0`).
    pub breath_or_attack: f32,
    /// Jawari buzzing bridge intensity (`0.0..=1.0`, primarily KotoSitar).
    pub jawari: f32,
    /// Shimmering sympathetic strings level (`0.0..=1.0`, primarily KotoSitar).
    pub sympathetic_mix: f32,
    /// Continuous soft D2/A2/D3 Tanpura drone bed level (`0.0..=1.0`).
    pub tanpura_level: f32,
    /// Ping-Pong Echo wet mix (`0.0..=1.0`).
    pub echo_mix: f32,
    /// Ping-Pong Echo base time in seconds.
    pub echo_time_s: f32,
    /// Ping-Pong Echo feedback (`0.0..=0.75`).
    pub echo_feedback: f32,
    /// Temple Space FDN Reverb wet mix (`0.0..=1.0`).
    pub temple_mix: f32,
    /// Master output trim (`0.2..=1.2`).
    pub master_gain: f32,
}

impl WorldPreset {
    /// Expressive Japanese bamboo Shakuhachi with Muraiki edge-chiff & temple hall space.
    pub fn samurai_shakuhachi() -> Self {
        Self {
            instrument: WorldInstrument::Shakuhachi,
            legato: true,
            glide_ms: 42.0,
            vibrato_rate_hz: 5.1,
            vibrato_depth_semi: 0.22,
            vibrato_delay_s: 0.22,
            brightness: 0.68,
            breath_or_attack: 0.72,
            jawari: 0.0,
            sympathetic_mix: 0.0,
            tanpura_level: 0.14,
            echo_mix: 0.22,
            echo_time_s: 0.34,
            echo_feedback: 0.38,
            temple_mix: 0.38,
            master_gain: 0.90,
        }
    }

    /// Soulful Armenian apricot-wood Duduk with hollow double-reed warmth & slow glide.
    pub fn armenian_duduk() -> Self {
        Self {
            instrument: WorldInstrument::Duduk,
            legato: true,
            glide_ms: 75.0,
            vibrato_rate_hz: 4.6,
            vibrato_depth_semi: 0.28,
            vibrato_delay_s: 0.28,
            brightness: 0.44,
            breath_or_attack: 0.55,
            jawari: 0.0,
            sympathetic_mix: 0.0,
            tanpura_level: 0.18,
            echo_mix: 0.18,
            echo_time_s: 0.42,
            echo_feedback: 0.35,
            temple_mix: 0.42,
            master_gain: 0.92,
        }
    }

    /// Kyoto/India Koto-Sitar with Jawari buzzing bridge, sympathetic strings & Tanpura drone.
    pub fn kyoto_sitar() -> Self {
        Self {
            instrument: WorldInstrument::KotoSitar,
            legato: false,
            glide_ms: 28.0,
            vibrato_rate_hz: 4.8,
            vibrato_depth_semi: 0.14,
            vibrato_delay_s: 0.15,
            brightness: 0.74,
            breath_or_attack: 0.68,
            jawari: 0.68,
            sympathetic_mix: 0.55,
            tanpura_level: 0.20,
            echo_mix: 0.24,
            echo_time_s: 0.32,
            echo_feedback: 0.40,
            temple_mix: 0.34,
            master_gain: 0.90,
        }
    }

    /// Eastern European hammered Cimbalom with bright metallic transient & rich harp sustain.
    pub fn eastern_cimbalom() -> Self {
        Self {
            instrument: WorldInstrument::Cimbalom,
            legato: false,
            glide_ms: 12.0,
            vibrato_rate_hz: 5.0,
            vibrato_depth_semi: 0.04,
            vibrato_delay_s: 0.30,
            brightness: 0.84,
            breath_or_attack: 0.82,
            jawari: 0.0,
            sympathetic_mix: 0.12,
            tanpura_level: 0.08,
            echo_mix: 0.20,
            echo_time_s: 0.28,
            echo_feedback: 0.36,
            temple_mix: 0.36,
            master_gain: 0.90,
        }
    }

    /// Singing Chinese Erhu bowed spike fiddle with nasal snakeskin resonator.
    pub fn silk_road_erhu() -> Self {
        Self {
            instrument: WorldInstrument::Erhu,
            legato: true,
            glide_ms: 68.0,
            vibrato_rate_hz: 5.6,
            vibrato_depth_semi: 0.34,
            vibrato_delay_s: 0.18,
            brightness: 0.62,
            breath_or_attack: 0.58,
            jawari: 0.0,
            sympathetic_mix: 0.0,
            tanpura_level: 0.12,
            echo_mix: 0.20,
            echo_time_s: 0.36,
            echo_feedback: 0.34,
            temple_mix: 0.38,
            master_gain: 0.90,
        }
    }

    /// Warm Levant fretless Oud plucked lute with rosewood bowl body.
    pub fn levant_oud() -> Self {
        Self {
            instrument: WorldInstrument::Oud,
            legato: false,
            glide_ms: 20.0,
            vibrato_rate_hz: 4.5,
            vibrato_depth_semi: 0.08,
            vibrato_delay_s: 0.20,
            brightness: 0.52,
            breath_or_attack: 0.60,
            jawari: 0.0,
            sympathetic_mix: 0.0,
            tanpura_level: 0.14,
            echo_mix: 0.18,
            echo_time_s: 0.30,
            echo_feedback: 0.32,
            temple_mix: 0.32,
            master_gain: 0.92,
        }
    }
}

/// Continuous shimmering D2 / A2 / D3 Tanpura drone bed (4-beat cyclic swell).
#[derive(Clone)]
struct TanpuraDrone {
    sample_rate: f32,
    phases: [f32; 3],
    cycle_phase: f32,
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
}

impl TanpuraDrone {
    fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8000.0),
            phases: [0.0, 0.31, 0.67],
            cycle_phase: 0.0,
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
    }

    fn clear(&mut self) {
        self.phases = [0.0, 0.31, 0.67];
        self.cycle_phase = 0.0;
        self.svf_l.clear();
        self.svf_r.clear();
    }

    #[inline]
    fn process(&mut self, level: f32) -> (f32, f32) {
        if level <= 1e-4 {
            return (0.0, 0.0);
        }
        // D2 (73.416 Hz), A2 (110.0 Hz), D3 (146.832 Hz)
        const FREQS: [f32; 3] = [73.41619, 110.0, 146.83238];
        const CYCLE_OFFSETS: [f32; 3] = [0.0, 0.33, 0.66];
        let sr = self.sample_rate;

        // Slow 4.8-second tanpura pluck cycle
        self.cycle_phase += (1.0 / 4.8) / sr;
        if self.cycle_phase >= 1.0 {
            self.cycle_phase -= 1.0;
        }

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;

        for s in 0..3 {
            let cyc = (self.cycle_phase + CYCLE_OFFSETS[s]).fract();
            // Gentle plucked-swell envelope per string
            let env = if cyc < 0.08 {
                cyc / 0.08
            } else {
                0.35 + 0.65 * (-2.2 * (cyc - 0.08)).exp()
            };

            self.phases[s] += FREQS[s] / sr;
            if self.phases[s] >= 1.0 {
                self.phases[s] -= 1.0;
            }
            let p = self.phases[s];
            // Jawari-like warm odd+even shimmer overtones (strictly band-limited)
            let base = (p * TAU).sin() * 0.55
                + (p * 2.0 * TAU).sin() * 0.32
                + (p * 3.0 * TAU).sin() * 0.20
                + (p * 4.0 * TAU).sin() * 0.14
                + (p * 5.0 * TAU).sin() * 0.09
                + (p * 6.0 * TAU).sin() * 0.05;
            // Subtle jawari harmonic bloom proportional to envelope
            let shimmer = base + 0.18 * env * (base * base - 0.25);

            let pan = (s as f32 - 1.0) * 0.45;
            sum_l += shimmer * env * (0.5 * (1.0 - pan)).sqrt();
            sum_r += shimmer * env * (0.5 * (1.0 + pan)).sqrt();
        }

        let l = self.svf_l.process(sum_l, 1150.0, 0.85, SvfMode::Lp12, sr);
        let r = self.svf_r.process(sum_r, 1150.0, 0.85, SvfMode::Lp12, sr);
        let g = level.clamp(0.0, 1.0) * 0.22;
        (l * g, r * g)
    }
}

/// 4-string sympathetic resonator bank (Tarab) for KotoSitar & Cimbalom.
#[derive(Clone)]
struct SympatheticBank {
    lines: [FracDelayLine; SYMPATHETIC_COUNT],
    losses: [LossFilter; SYMPATHETIC_COUNT],
    freqs: [f32; SYMPATHETIC_COUNT],
}

impl SympatheticBank {
    fn new() -> Self {
        Self {
            lines: core::array::from_fn(|_| FracDelayLine::new()),
            losses: [LossFilter::new(); SYMPATHETIC_COUNT],
            // D3, A3, D4, E4 (open shimmering pentatonic/raga sympathy)
            freqs: [146.83238, 220.0, 293.66476, 329.62756],
        }
    }

    fn clear(&mut self) {
        for l in &mut self.lines {
            l.clear();
        }
        for f in &mut self.losses {
            f.clear();
        }
    }

    #[inline]
    fn process(&mut self, excite: f32, mix: f32, sample_rate: f32) -> (f32, f32) {
        if mix <= 1e-4 {
            return (0.0, 0.0);
        }
        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        let inj = excite * 0.022;

        for i in 0..SYMPATHETIC_COUNT {
            let loss_pd = LossFilter::phase_delay_samples(0.84);
            let d = (sample_rate / self.freqs[i] - loss_pd).clamp(4.0, 2040.0);
            let rd = self.lines[i].read(d);
            let fb = self.losses[i].process(rd, 0.84, 0.9965);
            self.lines[i].push((fb + inj).clamp(-1.5, 1.5));

            let pan = (i as f32 / (SYMPATHETIC_COUNT - 1) as f32) * 1.4 - 0.7;
            out_l += rd * (0.5 * (1.0 - pan)).sqrt();
            out_r += rd * (0.5 * (1.0 + pan)).sqrt();
        }
        let g = mix.clamp(0.0, 1.0) * 0.32;
        (out_l * g, out_r * g)
    }
}

#[derive(Clone)]
struct WorldVoice {
    active: bool,
    gate: bool,
    note: u8,
    velocity: f32,
    age: u64,
    midi_smoother: Smoother,
    amp_env: AdsrEnv,
    vib_phase: f32,
    vib_ramp: f32,
    attack_timer: f32,
    // Waveguides
    wg_a: FracDelayLine,
    wg_b: FracDelayLine, // jet delay (Shakuhachi) or 2nd course steel string (Cimbalom)
    loss_a: LossFilter,
    loss_b: LossFilter,
    sat_a: Adaa1Tanh,
    dc_a: SrDcBlocker,
    dc_b: SrDcBlocker,
    // Body / formant / noise filters
    svf_noise: CytomicSvf,
    svf_f1: CytomicSvf,
    svf_f2: CytomicSvf,
    svf_f3: CytomicSvf,
    svf_tone: CytomicSvf,
    // Phase-locked subtle helper oscillator for rock-solid wind/bow fundamental initiation
    fund_phase: f32,
    // Plucked excitation burst counter
    excite_samples: usize,
    excite_total: usize,
    ring_tail_energy: f32,
}

impl WorldVoice {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            active: false,
            gate: false,
            note: 62,
            velocity: 0.0,
            age: 0,
            midi_smoother: Smoother::new(62.0, 35.0, sr),
            amp_env: AdsrEnv::new(),
            vib_phase: 0.0,
            vib_ramp: 0.0,
            attack_timer: 0.0,
            wg_a: FracDelayLine::new(),
            wg_b: FracDelayLine::new(),
            loss_a: LossFilter::new(),
            loss_b: LossFilter::new(),
            sat_a: Adaa1Tanh::new(),
            dc_a: SrDcBlocker::new(sr, 22.0),
            dc_b: SrDcBlocker::new(sr, 22.0),
            svf_noise: CytomicSvf::new(),
            svf_f1: CytomicSvf::new(),
            svf_f2: CytomicSvf::new(),
            svf_f3: CytomicSvf::new(),
            svf_tone: CytomicSvf::new(),
            fund_phase: 0.0,
            excite_samples: 0,
            excite_total: 1,
            ring_tail_energy: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32, glide_ms: f32) {
        let sr = sample_rate.max(8000.0);
        self.midi_smoother.set_time_ms(glide_ms.max(1.0), sr);
        self.dc_a.set_sample_rate(sr, 22.0);
        self.dc_b.set_sample_rate(sr, 22.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.gate = false;
        self.amp_env.reset();
        self.vib_ramp = 0.0;
        self.attack_timer = 0.0;
        self.wg_a.clear();
        self.wg_b.clear();
        self.loss_a.clear();
        self.loss_b.clear();
        self.sat_a.clear();
        self.dc_a.clear();
        self.dc_b.clear();
        self.svf_noise.clear();
        self.svf_f1.clear();
        self.svf_f2.clear();
        self.svf_f3.clear();
        self.svf_tone.clear();
        self.fund_phase = 0.0;
        self.excite_samples = 0;
        self.ring_tail_energy = 0.0;
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        preset: &WorldPreset,
        sample_rate: f32,
        is_legato_retrigger: bool,
    ) {
        self.note = note;
        self.velocity = velocity.clamp(0.08, 1.0);
        self.age = age;
        self.gate = true;
        self.midi_smoother.set_time_ms(preset.glide_ms.max(1.0), sample_rate);

        if is_legato_retrigger && self.active {
            // Smooth legato pitch glide without hard re-attack
            self.midi_smoother.set_target(note as f32);
            self.attack_timer = 0.0;
        } else {
            self.active = true;
            self.midi_smoother.reset(note as f32);
            self.amp_env.trigger();
            self.vib_ramp = 0.0;
            self.attack_timer = 0.0;
            self.ring_tail_energy = 1.0;

            match preset.instrument {
                WorldInstrument::Oud | WorldInstrument::KotoSitar | WorldInstrument::Cimbalom => {
                    self.wg_a.clear();
                    self.wg_b.clear();
                    self.loss_a.clear();
                    self.loss_b.clear();
                    let burst_ms = match preset.instrument {
                        WorldInstrument::Oud => 4.2,
                        WorldInstrument::KotoSitar => 2.6,
                        WorldInstrument::Cimbalom => 1.6,
                        _ => 3.0,
                    };
                    let n = ((burst_ms * 0.001 * sample_rate) as usize).max(16);
                    self.excite_samples = n;
                    self.excite_total = n;
                }
                _ => {
                    self.excite_samples = 0;
                }
            }
        }
    }

    fn note_off(&mut self) {
        self.gate = false;
        self.amp_env.release();
    }

    #[inline]
    fn process_sample(
        &mut self,
        preset: &WorldPreset,
        sample_rate: f32,
        pitch_bend_semi: f32,
        mod_wheel: f32,
        expression: f32,
        rng: &mut DetRng,
    ) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        // Instrument-tailored ADSR
        let adsr = match preset.instrument {
            WorldInstrument::Shakuhachi => [0.055, 0.18, 0.88, 0.24],
            WorldInstrument::Duduk => [0.085, 0.22, 0.90, 0.32],
            WorldInstrument::Erhu => [0.075, 0.20, 0.92, 0.26],
            WorldInstrument::Oud => [0.003, 0.35, 0.85, 0.65],
            WorldInstrument::KotoSitar => [0.002, 0.45, 0.90, 1.15],
            WorldInstrument::Cimbalom => [0.001, 0.60, 0.95, 1.60],
        };

        let env = self.amp_env.next(adsr, sample_rate);
        self.attack_timer += 1.0 / sample_rate;

        // Expressive vibrato with smooth delayed onset
        let vib_tau = preset.vibrato_delay_s.max(0.02);
        let vib_a = 1.0 - (-1.0 / (vib_tau * sample_rate)).exp();
        self.vib_ramp += vib_a * (if self.gate { 1.0 } else { 0.2 } - self.vib_ramp);

        self.vib_phase += preset.vibrato_rate_hz.clamp(0.5, 10.0) / sample_rate;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= 1.0;
        }
        let vib_depth = preset.vibrato_depth_semi * (1.0 + 1.2 * mod_wheel);
        let vib_semi = (self.vib_phase * TAU).sin() * vib_depth * self.vib_ramp;

        // Subtle meri/kari pitch scoop on Shakuhachi / Duduk attack
        let attack_scoop = match preset.instrument {
            WorldInstrument::Shakuhachi => -0.35 * (-self.attack_timer * 18.0).exp(),
            WorldInstrument::Duduk => -0.25 * (-self.attack_timer * 12.0).exp(),
            WorldInstrument::Erhu => -0.18 * (-self.attack_timer * 14.0).exp(),
            _ => 0.0,
        };

        let midi = self.midi_smoother.next() + pitch_bend_semi + vib_semi + attack_scoop;
        let freq = midi_note_to_hz(midi).clamp(32.0, sample_rate * 0.22);

        self.fund_phase += freq / sample_rate;
        if self.fund_phase >= 1.0 {
            self.fund_phase -= 1.0;
        }

        let expr = expression.clamp(0.15, 1.0);
        let vel = self.velocity;
        let bright = preset.brightness.clamp(0.05, 0.98);
        let noise = rng.next_bipolar();

        let (out_l, out_r) = match preset.instrument {
            WorldInstrument::Shakuhachi => {
                // Bamboo bore waveguide + breath jet + Muraiki overblow edge-chiff
                let loss_b = (0.62 + 0.28 * bright).clamp(0.45, 0.92);
                let bore_d = (sample_rate / freq - LossFilter::phase_delay_samples(loss_b)).clamp(4.0, 2040.0);
                let jet_d = (bore_d * 0.34).clamp(2.0, 680.0);

                let breath_env = env * (0.55 + 0.45 * vel) * expr;
                let chiff_env = (-self.attack_timer * 26.0).exp() * preset.breath_or_attack * (0.4 + 0.6 * vel);
                let air_noise = self.svf_noise.process(
                    noise,
                    (freq * 2.6 + 1100.0).clamp(900.0, 6500.0),
                    2.2,
                    SvfMode::Bp12,
                    sample_rate,
                );

                let bore_raw = self.wg_a.read(bore_d);
                let bore_refl = self.loss_a.process(bore_raw, loss_b, 0.945);

                // Nonlinear jet deflection + gentle phase-coherent air column coupling
                let jet_in = (breath_env * 0.85 + air_noise * 0.22 * breath_env - 0.52 * bore_refl)
                    .clamp(-2.0, 2.0);
                self.wg_b.push(jet_in);
                let jd = self.wg_b.read(jet_d).clamp(-1.4, 1.4);
                let jet_nl = (jd * jd * jd - jd).clamp(-1.0, 1.0);

                // Phase-coherent bamboo air fundamental reinforcement ensures instant speaking across range
                let air_fund = (self.fund_phase * TAU).sin() * 0.28
                    + (self.fund_phase * 2.0 * TAU).sin() * 0.14 * bright
                    + (self.fund_phase * 3.0 * TAU).sin() * 0.05 * bright;
                let bore_drive = self.sat_a.process(
                    (0.56 * bore_refl + 0.34 * jet_nl + 0.16 * air_fund * breath_env + 0.45 * chiff_env * air_noise)
                        * 1.25,
                );
                let bore_clean = self.dc_a.process(bore_drive);
                self.wg_a.push(bore_clean);

                // Bamboo body formants + airy breath chiff halo
                let f1 = self.svf_f1.process(bore_clean, 680.0, 2.4, SvfMode::Bp12, sample_rate);
                let f2 = self.svf_f2.process(bore_clean, 1720.0, 2.8, SvfMode::Bp12, sample_rate);
                let chiff_air = air_noise * (0.14 * breath_env + 0.55 * chiff_env);
                let body = (bore_clean * 0.55 + f1 * 0.35 + f2 * 0.25 + chiff_air) * breath_env.sqrt();
                let toned = self.svf_tone.process(body, 2200.0 + 4800.0 * bright, 0.75, SvfMode::Lp12, sample_rate);
                (toned * 0.88, toned * 0.88 + chiff_air * 0.12)
            }

            WorldInstrument::Duduk => {
                // Armenian double-reed apricot-wood flute: hollow quarter-wave odd-harmonic bore + warm wood formants
                let loss_b = (0.42 + 0.26 * bright).clamp(0.30, 0.78);
                // Half-period delay with inverted reflection produces warm hollow odd harmonics!
                let half_d = (sample_rate / (2.0 * freq) - LossFilter::phase_delay_samples(loss_b)).clamp(3.0, 2040.0);
                let breath = env * (0.55 + 0.45 * vel) * expr;

                let bore_raw = self.wg_a.read(half_d);
                let bore_refl = -self.loss_a.process(bore_raw, loss_b, 0.90);

                let reed_buzz = self.svf_noise.process(noise, 1350.0, 2.5, SvfMode::Bp12, sample_rate)
                    * 0.08
                    * preset.breath_or_attack;
                // Double-reed asymmetric soft-clipping flow + rich hollow reed harmonic core
                let reed_core = (self.fund_phase * TAU).sin() * 0.48
                    + (self.fund_phase * 2.0 * TAU).sin() * 0.14
                    + (self.fund_phase * 3.0 * TAU).sin() * 0.30
                    + (self.fund_phase * 5.0 * TAU).sin() * 0.12 * bright;
                let dp = breath * (0.55 * reed_core + reed_buzz) + 0.62 * bore_refl;
                let reed_out = self.dc_a.process(self.sat_a.process(dp * 1.45));
                self.wg_a.push(reed_out);

                // Apricot wood body resonances (hollow, warm, vocal)
                let f1 = self.svf_f1.process(reed_out, 430.0, 2.6, SvfMode::Bp12, sample_rate);
                let f2 = self.svf_f2.process(reed_out, 980.0, 3.2, SvfMode::Bp12, sample_rate);
                let f3 = self.svf_f3.process(reed_out, 1840.0, 3.0, SvfMode::Bp12, sample_rate);
                let warm = (reed_out * 0.36 + f1 * 0.48 + f2 * 0.42 + f3 * 0.22) * breath;
                let toned = self.svf_tone.process(warm, 1400.0 + 2800.0 * bright, 0.80, SvfMode::Lp12, sample_rate);
                (toned * 0.92, toned * 0.90)
            }

            WorldInstrument::Erhu => {
                // Chinese 2-string bowed spike fiddle: stick-slip bow waveguide + nasal snakeskin resonator
                let loss_b = (0.64 + 0.24 * bright).clamp(0.45, 0.92);
                let str_d = (sample_rate / freq - LossFilter::phase_delay_samples(loss_b)).clamp(4.0, 2040.0);
                let bow_vel = env * (0.50 + 0.50 * vel) * expr;

                let str_raw = self.wg_a.read(str_d);
                let str_refl = self.loss_a.process(str_raw, loss_b, 0.965);

                // Helmholtz stick-slip friction curve + rosin grit
                let dv = bow_vel - str_refl;
                let friction = (1.15 * dv * (-3.8 * dv.abs()).exp() + 0.16 * dv.tanh()).clamp(-1.2, 1.2);
                let rosin = self.svf_noise.process(noise, 2900.0, 2.0, SvfMode::Bp12, sample_rate)
                    * 0.10
                    * preset.breath_or_attack
                    * bow_vel;
                // Saw-like bowed harmonic seed for instant singing tone
                let saw_seed = (1.0 - 2.0 * self.fund_phase) * 0.22 * bow_vel;
                let next_str = self.dc_a.process(self.sat_a.process((str_refl * 0.82 + friction * 0.28 + saw_seed + rosin) * 1.15));
                self.wg_a.push(next_str);

                // Python-snakeskin resonator: singing nasal formant cluster
                let f1 = self.svf_f1.process(next_str, 540.0, 2.8, SvfMode::Bp12, sample_rate);
                let f2 = self.svf_f2.process(next_str, 1240.0, 3.8, SvfMode::Bp12, sample_rate);
                let f3 = self.svf_f3.process(next_str, 2680.0, 3.4, SvfMode::Bp12, sample_rate);
                let body = (next_str * 0.28 + f1 * 0.38 + f2 * 0.54 + f3 * 0.34) * bow_vel.sqrt();
                let toned = self.svf_tone.process(body, 2000.0 + 4200.0 * bright, 0.85, SvfMode::Lp12, sample_rate);
                (toned * 0.86, toned * 0.88)
            }

            WorldInstrument::Oud => {
                // Levant fretless plucked lute: warm risha pluck + rosewood bowl body
                let loss_b = (0.42 + 0.32 * bright).clamp(0.28, 0.84);
                let str_d = (sample_rate / freq - LossFilter::phase_delay_samples(loss_b)).clamp(4.0, 2040.0);

                let mut pluck = 0.0_f32;
                if self.excite_samples > 0 {
                    let u = 1.0 - (self.excite_samples as f32 / self.excite_total.max(1) as f32);
                    let w = (u * PI).sin();
                    let p_noise = self.svf_noise.process(
                        noise,
                        900.0 + 2400.0 * preset.breath_or_attack,
                        0.9,
                        SvfMode::Lp12,
                        sample_rate,
                    );
                    pluck = (p_noise * 0.85 + 0.35 * (u * TAU).sin()) * w * vel * 1.35;
                    self.excite_samples -= 1;
                }

                let decay_gain = if self.gate { 0.9942 } else { 0.986 };
                let str_raw = self.wg_a.read(str_d);
                let str_fb = self.loss_a.process(str_raw, loss_b, decay_gain);
                let str_in = self.dc_a.process((str_fb + pluck).clamp(-1.8, 1.8));
                self.wg_a.push(str_in);

                // Rosewood bowl resonances
                let f1 = self.svf_f1.process(str_raw, 185.0, 2.4, SvfMode::Bp12, sample_rate);
                let f2 = self.svf_f2.process(str_raw, 420.0, 2.6, SvfMode::Bp12, sample_rate);
                let f3 = self.svf_f3.process(str_raw, 940.0, 2.2, SvfMode::Bp12, sample_rate);
                let body = str_raw * 0.52 + f1 * 0.34 + f2 * 0.38 + f3 * 0.24;
                self.ring_tail_energy = self.ring_tail_energy * 0.9995 + body.abs() * 0.0005;
                (body * 0.85 * expr, body * 0.82 * expr)
            }

            WorldInstrument::KotoSitar => {
                // Plucked string + Jawari buzzing bridge nonlinearity
                let loss_b = (0.58 + 0.30 * bright).clamp(0.40, 0.92);
                let str_d = (sample_rate / freq - LossFilter::phase_delay_samples(loss_b)).clamp(4.0, 2040.0);

                let mut pluck = 0.0_f32;
                if self.excite_samples > 0 {
                    let u = 1.0 - (self.excite_samples as f32 / self.excite_total.max(1) as f32);
                    let w = (u * PI).sin();
                    let p_noise = self.svf_noise.process(
                        noise,
                        1800.0 + 4600.0 * preset.breath_or_attack,
                        1.1,
                        SvfMode::Lp12,
                        sample_rate,
                    );
                    pluck = (p_noise * 0.90 + 0.30 * w) * w * vel * 1.45;
                    self.excite_samples -= 1;
                }

                let decay_gain = if self.gate { 0.9960 } else { 0.990 };
                let str_raw = self.wg_a.read(str_d);

                // Jawari curved-bridge buzzing nonlinearity (asymmetric micro-rectification + ADAA1)
                let jaw = preset.jawari.clamp(0.0, 1.0);
                let buzz_raw = str_raw * str_raw * 1.6 - 0.18 * str_raw.abs();
                let buzz = self.dc_b.process(self.sat_a.process(buzz_raw * 2.2)) * jaw;

                let str_fb = self.loss_a.process(str_raw + buzz * 0.075, loss_b, decay_gain);
                let str_in = self.dc_a.process((str_fb + pluck).clamp(-1.8, 1.8));
                self.wg_a.push(str_in);

                // Gourd/paulownia resonance + shimmering Jawari harmonic bloom
                let f1 = self.svf_f1.process(str_raw + buzz * 0.45, 340.0, 2.2, SvfMode::Bp12, sample_rate);
                let f2 = self.svf_f2.process(str_raw + buzz * 0.85, 1680.0, 2.8, SvfMode::Bp12, sample_rate);
                let f3 = self.svf_f3.process(buzz, 3400.0, 2.4, SvfMode::Bp12, sample_rate);
                let sig = str_raw * 0.50 + f1 * 0.28 + f2 * 0.42 + f3 * 0.32;
                self.ring_tail_energy = self.ring_tail_energy * 0.9996 + sig.abs() * 0.0004;
                (sig * 0.85 * expr, (sig * 0.80 + f3 * 0.14) * expr)
            }

            WorldInstrument::Cimbalom => {
                // Eastern European hammered dulcimer: bright metallic struck transient + dual detuned steel courses
                let loss_b = (0.72 + 0.22 * bright).clamp(0.55, 0.95);
                let pd = LossFilter::phase_delay_samples(loss_b);
                let d_a = (sample_rate / freq - pd).clamp(4.0, 2040.0);
                let d_b = (sample_rate / (freq * 1.0021) - pd).clamp(4.0, 2040.0); // +3.6 cents course detune

                let mut strike = 0.0_f32;
                if self.excite_samples > 0 {
                    let u = 1.0 - (self.excite_samples as f32 / self.excite_total.max(1) as f32);
                    let w = (u * PI).sin();
                    let click = self.svf_noise.process(
                        noise,
                        3200.0 + 4800.0 * preset.breath_or_attack,
                        1.4,
                        SvfMode::Bp12,
                        sample_rate,
                    );
                    strike = (click * 0.95 + 0.55 * w) * w * vel * 1.55;
                    self.excite_samples -= 1;
                }

                let decay_gain = if self.gate { 0.9974 } else { 0.9942 };
                let ra = self.wg_a.read(d_a);
                let rb = self.wg_b.read(d_b);
                let fba = self.loss_a.process(ra, loss_b, decay_gain);
                let fbb = self.loss_b.process(rb, loss_b * 0.98, decay_gain);

                self.wg_a.push(self.dc_a.process((fba + strike).clamp(-1.8, 1.8)));
                self.wg_b.push(self.dc_b.process((fbb + strike * 0.92).clamp(-1.8, 1.8)));

                // Spruce soundboard resonance + wide stereo course spread
                let body_l = ra * 0.58 + rb * 0.26 + self.svf_f1.process(ra, 310.0, 2.0, SvfMode::Bp12, sample_rate) * 0.26;
                let body_r = rb * 0.58 + ra * 0.26 + self.svf_f2.process(rb, 780.0, 2.2, SvfMode::Bp12, sample_rate) * 0.26;
                self.ring_tail_energy = self.ring_tail_energy * 0.9997 + (body_l.abs() + body_r.abs()) * 0.00015;
                (body_l * 0.78 * expr, body_r * 0.78 * expr)
            }
        };

        // Deactivate voice cleanly once finished
        match preset.instrument {
            WorldInstrument::Shakuhachi | WorldInstrument::Duduk | WorldInstrument::Erhu => {
                if !self.amp_env.is_active() {
                    self.active = false;
                }
            }
            WorldInstrument::Oud | WorldInstrument::KotoSitar | WorldInstrument::Cimbalom => {
                if !self.gate && !self.amp_env.is_active() && self.ring_tail_energy < 1e-4 {
                    self.active = false;
                }
            }
        }

        (out_l, out_r)
    }
}

/// Temple Space FDN Reverb + Stereo Ping-Pong Echo (zero alloc in `process()`).
#[derive(Clone)]
struct TempleFxChain {
    sample_rate: f32,
    echo_l: Vec<f32>,
    echo_r: Vec<f32>,
    echo_idx: usize,
    echo_lp_l: f32,
    echo_lp_r: f32,
    fdn: Box<FdnSpace>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl TempleFxChain {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let max_echo = ((1.6 * sr) as usize).max(1024);
        Self {
            sample_rate: sr,
            echo_l: vec![0.0; max_echo],
            echo_r: vec![0.0; max_echo],
            echo_idx: 0,
            echo_lp_l: 0.0,
            echo_lp_r: 0.0,
            fdn: Box::new(FdnSpace::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
        }
    }

    fn clear(&mut self) {
        self.echo_l.fill(0.0);
        self.echo_r.fill(0.0);
        self.echo_idx = 0;
        self.echo_lp_l = 0.0;
        self.echo_lp_r = 0.0;
        self.fdn.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        echo_mix: f32,
        echo_time_s: f32,
        echo_fb: f32,
        temple_mix: f32,
    ) -> (f32, f32) {
        // 1. Stereo Ping-Pong Echo
        let max_d = (self.echo_l.len().saturating_sub(4)) as f32;
        let dl_samps = (echo_time_s.clamp(0.05, 1.2) * self.sample_rate).clamp(16.0, max_d);
        let dr_samps = (dl_samps * 1.25).min(max_d);

        let raw_l = read_ring_linear(&self.echo_l, self.echo_idx, dl_samps);
        let raw_r = read_ring_linear(&self.echo_r, self.echo_idx, dr_samps);

        let damp = (-TAU * 3600.0 / self.sample_rate).exp().clamp(0.05, 0.96);
        self.echo_lp_l = (1.0 - damp) * raw_l + damp * self.echo_lp_l;
        self.echo_lp_r = (1.0 - damp) * raw_r + damp * self.echo_lp_r;

        let fb = echo_fb.clamp(0.0, 0.72);
        self.echo_l[self.echo_idx] = in_l + self.echo_lp_r * fb;
        self.echo_r[self.echo_idx] = in_r + self.echo_lp_l * fb;
        self.echo_idx += 1;
        if self.echo_idx >= self.echo_l.len() {
            self.echo_idx = 0;
        }

        let em = echo_mix.clamp(0.0, 1.0);
        let dry_l = in_l + self.echo_lp_l * em;
        let dry_r = in_r + self.echo_lp_r * em;

        // 2. Temple Space 8-channel Householder FDN Reverb
        let (wet_l, wet_r) = self.fdn.process(0.5 * (dry_l + dry_r));
        let tm = temple_mix.clamp(0.0, 1.0);
        let out_l = self.dc_l.process(dry_l * (1.0 - 0.30 * tm) + wet_l * tm * 1.25);
        let out_r = self.dc_r.process(dry_r * (1.0 - 0.30 * tm) + wet_r * tm * 1.25);
        (soft_limit(out_l), soft_limit(out_r))
    }
}

/// Pure-DSP World Cinema Suite (`SympWorldEngine`) — 6 Physical Models + Tanpura Drone + Temple Space.
#[derive(Clone)]
pub struct SympWorldEngine {
    sample_rate: f32,
    preset: WorldPreset,
    voices: [WorldVoice; WORLD_VOICES],
    voice_age_counter: u64,
    tanpura: TanpuraDrone,
    sympathetic: SympatheticBank,
    fx: TempleFxChain,
    rng: DetRng,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    expression_val: f32,
    expression: Smoother,
    tanpura_smoother: Smoother,
}

impl SympWorldEngine {
    pub fn new(sample_rate: f32, preset: WorldPreset) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            preset,
            voices: core::array::from_fn(|_| WorldVoice::new(sr)),
            voice_age_counter: 0,
            tanpura: TanpuraDrone::new(sr),
            sympathetic: SympatheticBank::new(),
            fx: TempleFxChain::new(sr),
            rng: DetRng::new(0x5091_D00D_7E49_CAFE),
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            expression_val: 0.85,
            expression: Smoother::new(0.85, 12.0, sr),
            tanpura_smoother: Smoother::new(preset.tanpura_level.clamp(0.0, 1.0), 30.0, sr),
        }
    }

    pub fn set_preset(&mut self, preset: WorldPreset) {
        let instr_changed = self.preset.instrument != preset.instrument;
        self.preset = preset;
        self.tanpura_smoother.set_target(preset.tanpura_level.clamp(0.0, 1.0));
        if instr_changed {
            for v in &mut self.voices {
                v.clear();
            }
            self.sympathetic.clear();
        }
    }

    pub fn set_instrument(&mut self, instrument: WorldInstrument) {
        if self.preset.instrument != instrument {
            self.preset.instrument = instrument;
            for v in &mut self.voices {
                v.clear();
            }
            self.sympathetic.clear();
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        if (sr - self.sample_rate).abs() < 1.0 {
            return;
        }
        self.sample_rate = sr;
        for v in &mut self.voices {
            v.set_sample_rate(sr, self.preset.glide_ms);
        }
        self.tanpura.set_sample_rate(sr);
        self.expression.set_time_ms(12.0, sr);
        self.tanpura_smoother.set_time_ms(30.0, sr);
        self.fx = TempleFxChain::new(sr);
    }

    pub fn set_tanpura_level(&mut self, level: f32) {
        self.preset.tanpura_level = level.clamp(0.0, 1.0);
        self.tanpura_smoother.set_target(self.preset.tanpura_level);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.tanpura.clear();
        self.sympathetic.clear();
        self.fx.clear();
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter += 1;
                let age = self.voice_age_counter;
                if self.preset.legato {
                    let is_legato = self.voices[0].active && self.voices[0].gate;
                    self.voices[0].note_on(note, velocity, age, &self.preset, self.sample_rate, is_legato);
                } else {
                    let mut slot = 0usize;
                    let mut oldest = u64::MAX;
                    for (i, v) in self.voices.iter().enumerate() {
                        if !v.active {
                            slot = i;
                            break;
                        }
                        if v.age < oldest {
                            oldest = v.age;
                            slot = i;
                        }
                    }
                    self.voices[slot].note_on(note, velocity, age, &self.preset, self.sample_rate, false);
                }
            }
            SympEventKind::NoteOff { note } => {
                if self.preset.legato {
                    if self.voices[0].active && self.voices[0].note == note {
                        self.voices[0].note_off();
                    }
                } else {
                    for v in &mut self.voices {
                        if v.active && v.note == note {
                            v.note_off();
                        }
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    11 => self.expression.set_target(0.15 + 0.85 * v),
                    74 => self.preset.brightness = v,
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.expression.set_target(0.25 + 0.75 * pressure.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    /// Zero-allocation, sample-accurate physical-model audio rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let master = self.preset.master_gain.clamp(0.0, 1.25);

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let expr = self.expression.next();
            let tanpura_lvl = self.tanpura_smoother.next();

            let mut inst_l = 0.0_f32;
            let mut inst_r = 0.0_f32;
            let voice_count = if self.preset.legato { 1 } else { WORLD_VOICES };

            for v_idx in 0..voice_count {
                if !self.voices[v_idx].active {
                    continue;
                }
                let (vl, vr) = self.voices[v_idx].process_sample(
                    &self.preset,
                    self.sample_rate,
                    self.pitch_bend_semi,
                    self.mod_wheel,
                    expr,
                    &mut self.rng,
                );
                inst_l += vl;
                inst_r += vr;
            }

            // Sympathetic strings (KotoSitar / Cimbalom)
            let (symp_l, symp_r) = self.sympathetic.process(
                0.5 * (inst_l + inst_r),
                self.preset.sympathetic_mix,
                self.sample_rate,
            );

            // Continuous Tanpura D2 / A2 / D3 drone bed
            let (tan_l, tan_r) = self.tanpura.process(tanpura_lvl);

            let dry_l = (inst_l + symp_l + tan_l) * master;
            let dry_r = (inst_r + symp_r + tan_r) * master;

            // Temple Space FDN Reverb & Ping-Pong Echo
            let (fx_l, fx_r) = self.fx.process(
                dry_l,
                dry_r,
                self.preset.echo_mix,
                self.preset.echo_time_s,
                self.preset.echo_feedback,
                self.preset.temple_mix,
            );
            out_l[i] = fx_l;
            out_r[i] = fx_r;
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Rich Factory Preset Banks & SympInstrument Control Surfaces
// ============================================================================

impl CloudPreset {
    pub fn choir_nebula() -> Self {
        let mut p = Self::glass_cathedral();
        p.source = CloudSource::ChoirCloud; p.size_ms = 260.0; p.density = 18.0;
        p.halo = 0.48; p.plate_mix = 0.54; p.shimmer_mix = 0.42; p
    }
    pub fn cello_mist() -> Self {
        let mut p = Self::dark_orbit();
        p.source = CloudSource::CelloHarmonics; p.size_ms = 220.0; p.cutoff_hz = 2200.0;
        p.reverse_prob = 0.35; p.plate_mix = 0.46; p
    }
    pub fn reverse_crystal() -> Self {
        let mut p = Self::glass_cathedral();
        p.reverse_prob = 0.90; p.size_ms = 140.0; p.density = 28.0; p.delay_mix = 0.38; p
    }
    pub fn pulse_arpeggio() -> Self {
        let mut p = Self::glass_cathedral();
        p.pulse_regularity = 0.95; p.size_ms = 65.0; p.density = 32.0; p.pitch_spray = 0.65;
        p.delay_mix = 0.42; p
    }
    pub fn frozen_horizon() -> Self {
        let mut p = Self::choir_nebula();
        p.scan = 0.0; p.spray = 0.08; p.size_ms = 380.0; p.density = 14.0;
        p.amp_adsr = [1.2, 1.0, 0.90, 2.2]; p
    }
    pub fn shimmer_halo() -> Self {
        let mut p = Self::glass_cathedral();
        p.halo = 0.82; p.shimmer_mix = 0.58; p.plate_mix = 0.58; p.plate_size = 0.92; p
    }
    pub fn granular_sub_pad() -> Self {
        let mut p = Self::dark_orbit();
        p.sub_level = 0.65; p.cutoff_hz = 750.0; p.tape_drive = 2.4; p.plate_mix = 0.36; p
    }
    pub fn solar_wind() -> Self {
        let mut p = Self::glass_cathedral();
        p.source = CloudSource::ChoirCloud; p.spray = 0.72; p.spread = 1.0;
        p.orbit_rate_hz = 0.25; p.orbit_depth = 0.80; p
    }
}

const CLOUD_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Source", "Grain", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(1, "Position", "Grain", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(2, "Spray", "Grain", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(3, "Grain Size", "Grain", 25.0, 450.0, 175.0, "ms", false),
    ParamSpec::new(4, "Density", "Grain", 4.0, 48.0, 22.0, "g/s", false),
    ParamSpec::new(5, "Reverse", "Grain", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(6, "Spread", "Grain", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(7, "Halo", "Grain", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(8, "Cutoff", "Filter", 40.0, 18000.0, 5600.0, "Hz", false),
    ParamSpec::new(9, "Resonance", "Filter", 0.5, 12.0, 1.2, "Q", false),
    ParamSpec::new(10, "Shimmer", "Space", 0.0, 0.65, 0.32, "", false),
    ParamSpec::new(11, "Reverb", "Space", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(12, "Delay", "Space", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(13, "Master", "Out", 0.0, 1.0, 0.90, "", false),
];

const CLOUD_PRESETS: &[(&str, &str)] = &[
    ("Glass Cathedral", "Granular Pad"),
    ("Dark Orbit", "Granular Drone"),
    ("Choir Nebula", "Choir Pad"),
    ("Cello Mist", "Strings Pad"),
    ("Reverse Crystal", "Texture"),
    ("Pulse Arpeggio", "Rhythmic"),
    ("Frozen Horizon", "Ambient"),
    ("Shimmer Halo", "Shimmer"),
    ("Granular Sub Pad", "Bass Pad"),
    ("Solar Wind", "Atmosphere"),
];

impl SympInstrument for SympCloudEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.cloud" }
    fn display_name(&self) -> &'static str { "SYMP Cloud" }
    fn category(&self) -> &'static str { "Granular" }
    fn param_specs(&self) -> &'static [ParamSpec] { CLOUD_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.source {
                CloudSource::BowedGlass => 0.0,
                CloudSource::ChoirCloud => 1.0,
                CloudSource::CelloHarmonics => 2.0,
            },
            1 => self.preset.position,
            2 => self.preset.spray,
            3 => self.preset.size_ms,
            4 => self.preset.density,
            5 => self.preset.reverse_prob,
            6 => self.preset.spread,
            7 => self.preset.halo,
            8 => self.preset.cutoff_hz,
            9 => self.preset.resonance,
            10 => self.preset.shimmer_mix,
            11 => self.preset.plate_mix,
            12 => self.preset.delay_mix,
            13 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = CLOUD_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => {
                let src = match v as u32 {
                    0 => CloudSource::BowedGlass,
                    1 => CloudSource::ChoirCloud,
                    _ => CloudSource::CelloHarmonics,
                };
                if self.preset.source != src {
                    self.preset.source = src;
                    self.init();
                }
            }
            1 => self.set_position(v),
            2 => self.preset.spray = v,
            3 => self.preset.size_ms = v,
            4 => self.preset.density = v,
            5 => self.preset.reverse_prob = v,
            6 => self.preset.spread = v,
            7 => self.preset.halo = v,
            8 => self.set_cutoff_hz(v),
            9 => self.preset.resonance = v,
            10 => self.preset.shimmer_mix = v,
            11 => self.preset.plate_mix = v,
            12 => self.preset.delay_mix = v,
            13 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { CLOUD_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CLOUD_PRESETS.len() - 1);
        let (name, category) = CLOUD_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(CLOUD_PRESETS.len() - 1) {
            0 => CloudPreset::glass_cathedral(),
            1 => CloudPreset::dark_orbit(),
            2 => CloudPreset::choir_nebula(),
            3 => CloudPreset::cello_mist(),
            4 => CloudPreset::reverse_crystal(),
            5 => CloudPreset::pulse_arpeggio(),
            6 => CloudPreset::frozen_horizon(),
            7 => CloudPreset::shimmer_halo(),
            8 => CloudPreset::granular_sub_pad(),
            _ => CloudPreset::solar_wind(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympCloudEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympCloudEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympCloudEngine::process(self, events, out_l, out_r);
    }
}

impl WorldPreset {
    pub fn temple_shakuhachi_drone() -> Self {
        let mut p = Self::samurai_shakuhachi();
        p.tanpura_level = 0.32; p.temple_mix = 0.45; p.echo_mix = 0.28; p
    }
    pub fn desert_duduk() -> Self {
        let mut p = Self::armenian_duduk();
        p.vibrato_depth_semi = 0.32; p.temple_mix = 0.50; p.echo_mix = 0.24; p
    }
    pub fn raga_sitar() -> Self {
        let mut p = Self::kyoto_sitar();
        p.jawari = 0.85; p.sympathetic_mix = 0.72; p.tanpura_level = 0.36; p
    }
    pub fn midnight_erhu() -> Self {
        let mut p = Self::silk_road_erhu();
        p.glide_ms = 75.0; p.vibrato_depth_semi = 0.28; p.temple_mix = 0.42; p
    }
}

const WORLD_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Instrument", "Model", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(1, "Expression", "Expr", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(2, "Exciter / Breath", "Tone", 0.0, 1.0, 0.60, "", false),
    ParamSpec::new(3, "Body / Bore", "Tone", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(4, "Jawari / Buzz", "Tone", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(5, "Vibrato Depth", "Expr", 0.0, 1.0, 0.22, "st", false),
    ParamSpec::new(6, "Vibrato Rate", "Expr", 1.0, 10.0, 5.1, "Hz", false),
    ParamSpec::new(7, "Glide", "Expr", 2.0, 250.0, 42.0, "ms", false),
    ParamSpec::new(8, "Tanpura Drone", "Drone", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(9, "Space Mix", "FX", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(10, "Echo Mix", "FX", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(11, "Master", "Out", 0.2, 1.2, 0.90, "", false),
];

const WORLD_PRESETS: &[(&str, &str)] = &[
    ("Samurai Shakuhachi", "Bamboo Flute"),
    ("Armenian Duduk", "Double Reed"),
    ("Kyoto Sitar", "Plucked String"),
    ("Eastern Cimbalom", "Hammered Dulcimer"),
    ("Silk Road Erhu", "Bowed String"),
    ("Levant Oud", "Plucked Lute"),
    ("Temple Shakuhachi Drone", "Bamboo Flute"),
    ("Desert Duduk", "Double Reed"),
    ("Raga Sitar", "Plucked String"),
    ("Midnight Erhu", "Bowed String"),
];

impl SympInstrument for SympWorldEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.world" }
    fn display_name(&self) -> &'static str { "SYMP World" }
    fn category(&self) -> &'static str { "World" }
    fn param_specs(&self) -> &'static [ParamSpec] { WORLD_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.instrument {
                WorldInstrument::Shakuhachi => 0.0,
                WorldInstrument::Duduk => 1.0,
                WorldInstrument::Erhu => 2.0,
                WorldInstrument::Oud => 3.0,
                WorldInstrument::KotoSitar => 4.0,
                WorldInstrument::Cimbalom => 5.0,
            },
            1 => self.expression_val,
            2 => self.preset.breath_or_attack,
            3 => self.preset.brightness,
            4 => self.preset.jawari,
            5 => self.preset.vibrato_depth_semi,
            6 => self.preset.vibrato_rate_hz,
            7 => self.preset.glide_ms,
            8 => self.preset.tanpura_level,
            9 => self.preset.temple_mix,
            10 => self.preset.echo_mix,
            11 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = WORLD_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.set_instrument(match v as u32 {
                0 => WorldInstrument::Shakuhachi,
                1 => WorldInstrument::Duduk,
                2 => WorldInstrument::Erhu,
                3 => WorldInstrument::Oud,
                4 => WorldInstrument::KotoSitar,
                _ => WorldInstrument::Cimbalom,
            }),
            1 => {
                self.expression_val = v;
                self.expression.set_target(v);
            }
            2 => self.preset.breath_or_attack = v,
            3 => self.preset.brightness = v,
            4 => self.preset.jawari = v,
            5 => self.preset.vibrato_depth_semi = v,
            6 => self.preset.vibrato_rate_hz = v,
            7 => self.preset.glide_ms = v,
            8 => self.set_tanpura_level(v),
            9 => self.preset.temple_mix = v,
            10 => self.preset.echo_mix = v,
            11 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { WORLD_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(WORLD_PRESETS.len() - 1);
        let (name, category) = WORLD_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(WORLD_PRESETS.len() - 1) {
            0 => WorldPreset::samurai_shakuhachi(),
            1 => WorldPreset::armenian_duduk(),
            2 => WorldPreset::kyoto_sitar(),
            3 => WorldPreset::eastern_cimbalom(),
            4 => WorldPreset::silk_road_erhu(),
            5 => WorldPreset::levant_oud(),
            6 => WorldPreset::temple_shakuhachi_drone(),
            7 => WorldPreset::desert_duduk(),
            8 => WorldPreset::raga_sitar(),
            _ => WorldPreset::midnight_erhu(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympWorldEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympWorldEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympWorldEngine::process(self, events, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_and_check_cloud(preset: CloudPreset, sr: f32) -> (f32, f32) {
        let mut eng = SympCloudEngine::new(sr, preset);
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let note = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.80 } },
        ];
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..240 {
            let evs: &[SympEvent] = if blk == 0 { &note } else { &[] };
            eng.process(evs, &mut l, &mut r);
            for (&sl, &sr_v) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_v.is_finite(), "Non-finite Cloud sample");
                peak = peak.max(sl.abs()).max(sr_v.abs());
                energy += sl * sl + sr_v * sr_v;
            }
        }
        let rms = (energy / (240.0 * 256.0)).sqrt();
        assert!(peak <= 1.0, "Cloud peak exceeded 1.0: {peak}");
        assert!(rms > 0.015, "Cloud RMS too quiet: {rms}");
        (rms, peak)
    }

    fn render_and_check_world(preset: WorldPreset, sr: f32) -> (f32, f32) {
        let mut eng = SympWorldEngine::new(sr, preset);
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        let note1 = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 62, velocity: 0.85 },
        }];
        let note2 = [SympEvent {
            sample_offset: 16,
            kind: SympEventKind::NoteOn { note: 69, velocity: 0.82 },
        }];
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..240 {
            let evs: &[SympEvent] = if blk == 0 {
                &note1
            } else if blk == 90 {
                &note2
            } else {
                &[]
            };
            eng.process(evs, &mut l, &mut r);
            for (&sl, &sr_v) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_v.is_finite(), "Non-finite SYMP World sample");
                peak = peak.max(sl.abs()).max(sr_v.abs());
                energy += sl * sl + sr_v * sr_v;
            }
        }
        let rms = (energy / (240.0 * 256.0)).sqrt();
        assert!(peak <= 1.0, "SYMP World peak exceeded 1.0: {peak}");
        assert!(rms > 0.015, "SYMP World RMS too quiet: {rms}");
        (rms, peak)
    }

    #[test]
    fn cloud_presets_render_cleanly_at_48k_and_96k() {
        render_and_check_cloud(CloudPreset::glass_cathedral(), 48_000.0);
        render_and_check_cloud(CloudPreset::dark_orbit(), 48_000.0);
        render_and_check_cloud(CloudPreset::glass_cathedral(), 96_000.0);
    }

    #[test]
    fn world_presets_render_cleanly_at_48k_and_96k() {
        render_and_check_world(WorldPreset::samurai_shakuhachi(), 48_000.0);
        render_and_check_world(WorldPreset::armenian_duduk(), 48_000.0);
        render_and_check_world(WorldPreset::kyoto_sitar(), 48_000.0);
        render_and_check_world(WorldPreset::eastern_cimbalom(), 48_000.0);
        render_and_check_world(WorldPreset::silk_road_erhu(), 48_000.0);
        render_and_check_world(WorldPreset::levant_oud(), 48_000.0);
        render_and_check_world(WorldPreset::samurai_shakuhachi(), 96_000.0);
    }

    #[test]
    fn engines_are_bit_deterministic() {
        let mut sa = SympCloudEngine::new(48_000.0, CloudPreset::glass_cathedral());
        let mut sb = SympCloudEngine::new(48_000.0, CloudPreset::glass_cathedral());
        let ev = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 64, velocity: 0.8 },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];
        sa.process(&ev, &mut al, &mut ar);
        sb.process(&ev, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        let mut wa = SympWorldEngine::new(48_000.0, WorldPreset::kyoto_sitar());
        let mut wb = SympWorldEngine::new(48_000.0, WorldPreset::kyoto_sitar());
        wa.process(&ev, &mut al, &mut ar);
        wb.process(&ev, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);
    }
}
