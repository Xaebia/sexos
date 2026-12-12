//! Project SYMP Wave — Clean-Room Pure-Rust Band-Limited Wavetable Synthesizer.
//!
//! Engineered from first principles following `dsp-for-vibecoders` invariants:
//! - 9-level FFT mip-mapped wavetables (2048 samples x 16 morphable frames) with
//!   crossfaded mip transitions inside the `0.475 * fs` guard band (< -80 dB aliasing)
//! - Dual oscillators with up to 7-voice stereo unison + warp modes (Bend/Asym/Sync/FM)
//! - PolyBLEP sub oscillator + deterministic noise
//! - Per-voice Cytomic TPT ZDF-SVF filter + overflow-safe ADAA1 `tanh` drive + SR-invariant DC blocker
//! - 8-voice polyphony with sample-accurate MIDI splitting, 2 ADSRs, 2 LFOs
//! - Studio FX chain: ADAA1 Drive -> Stereo Chorus -> Ping-Pong Delay -> Modulated All-Pass Plate Reverb
//! - Zero external crate dependencies, zero heap allocations inside `process()`, bit-deterministic.

use alloc::{vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::primitives::{Adaa1Tanh, Adaa2Tanh, PlateReverb, PolyBlepOsc, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::simd_core::{F32x4, SimdCytomicSvf4, VoiceSleepGate};
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const WT_SIZE: usize = 2048;
pub const WT_MASK: usize = WT_SIZE - 1;
pub const WT_FRAMES: usize = 16;
pub const WT_MIPS: usize = 10; // Mip 0: 512 harmonics .. Mip 8: 2 harmonics .. Mip 9: pure fundamental (1 harmonic)
const MAX_VOICES: usize = 8;
const MAX_UNISON: usize = 7;
const VOICE_PAN: [f32; MAX_VOICES] = [-0.24, 0.24, -0.16, 0.16, -0.30, 0.30, -0.10, 0.10];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveTableKind {
    Prime = 0,
    Bloom = 1,
    Chime = 2,
    Vox = 3,
}

impl WaveTableKind {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Prime,
            1 => Self::Bloom,
            2 => Self::Chime,
            _ => Self::Vox,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarpMode {
    None = 0,
    Bend = 1,
    Asym = 2,
    WindowedSync = 3,
    FmFromB = 4,
}

impl WarpMode {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Bend,
            2 => Self::Asym,
            3 => Self::WindowedSync,
            _ => Self::FmFromB,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WavePreset {
    pub table_a: WaveTableKind,
    pub table_b: WaveTableKind,
    pub pos_a: f32,
    pub pos_b: f32,
    pub level_a: f32,
    pub level_b: f32,
    pub semi_b: f32,
    pub sub_level: f32,
    pub unison_count: usize,
    pub unison_detune_cents: f32,
    pub unison_spread: f32,
    pub warp_mode: WarpMode,
    pub warp_amount: f32,
    pub filter_mode: SvfMode,
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub env_to_cutoff: f32,
    pub lfo_to_pos: f32,
    pub lfo_rate_hz: f32,
    pub drive: f32,
    pub amp_adsr: [f32; 4], // attack_s, decay_s, sustain, release_s
    pub mod_adsr: [f32; 4],
    pub chorus_mix: f32,
    pub delay_mix: f32,
    pub plate_mix: f32,
    pub plate_size: f32,
    pub plate_damp: f32,
}

impl WavePreset {
    /// Lush supersaw / wavetable lead with stereo unison, ADAA1 drive & plate reverb.
    pub fn cyber_lead() -> Self {
        Self {
            table_a: WaveTableKind::Prime,
            table_b: WaveTableKind::Bloom,
            pos_a: 0.35,
            pos_b: 0.60,
            level_a: 0.72,
            level_b: 0.48,
            semi_b: 12.0,
            sub_level: 0.32,
            unison_count: 5,
            unison_detune_cents: 16.0,
            unison_spread: 0.75,
            warp_mode: WarpMode::Bend,
            warp_amount: 0.28,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 1850.0,
            resonance: 2.2,
            env_to_cutoff: 5200.0,
            lfo_to_pos: 0.25,
            lfo_rate_hz: 0.85,
            drive: 1.8,
            amp_adsr: [0.008, 0.28, 0.72, 0.35],
            mod_adsr: [0.012, 0.38, 0.25, 0.30],
            chorus_mix: 0.26,
            delay_mix: 0.22,
            plate_mix: 0.30,
            plate_size: 0.68,
            plate_damp: 0.38,
        }
    }

    /// Shimmering morphing glass & vocal pad.
    pub fn glass_pad() -> Self {
        Self {
            table_a: WaveTableKind::Chime,
            table_b: WaveTableKind::Vox,
            pos_a: 0.25,
            pos_b: 0.50,
            level_a: 0.62,
            level_b: 0.58,
            semi_b: 0.0,
            sub_level: 0.18,
            unison_count: 7,
            unison_detune_cents: 22.0,
            unison_spread: 0.90,
            warp_mode: WarpMode::FmFromB,
            warp_amount: 0.22,
            filter_mode: SvfMode::Lp12,
            cutoff_hz: 1100.0,
            resonance: 1.4,
            env_to_cutoff: 3200.0,
            lfo_to_pos: 0.42,
            lfo_rate_hz: 0.32,
            drive: 1.2,
            amp_adsr: [0.42, 0.80, 0.78, 1.25],
            mod_adsr: [0.55, 0.95, 0.50, 1.10],
            chorus_mix: 0.38,
            delay_mix: 0.24,
            plate_mix: 0.46,
            plate_size: 0.84,
            plate_damp: 0.30,
        }
    }

    /// Punchy resonant mono/poly bass with ADAA1 saturation.
    pub fn acid_bass() -> Self {
        Self {
            table_a: WaveTableKind::Prime,
            table_b: WaveTableKind::Prime,
            pos_a: 0.15,
            pos_b: 0.75,
            level_a: 0.80,
            level_b: 0.35,
            semi_b: 0.0,
            sub_level: 0.52,
            unison_count: 3,
            unison_detune_cents: 8.0,
            unison_spread: 0.35,
            warp_mode: WarpMode::Asym,
            warp_amount: 0.38,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 320.0,
            resonance: 4.5,
            env_to_cutoff: 3800.0,
            lfo_to_pos: 0.12,
            lfo_rate_hz: 1.4,
            drive: 2.8,
            amp_adsr: [0.004, 0.22, 0.55, 0.16],
            mod_adsr: [0.003, 0.18, 0.10, 0.14],
            chorus_mix: 0.10,
            delay_mix: 0.12,
            plate_mix: 0.12,
            plate_size: 0.42,
            plate_damp: 0.55,
        }
    }

    /// Wide 7-voice supersaw anthem stack.
    pub fn hyper_saw() -> Self {
        Self {
            table_a: WaveTableKind::Prime,
            table_b: WaveTableKind::Prime,
            pos_a: 0.05,
            pos_b: 0.90,
            level_a: 0.78,
            level_b: 0.52,
            semi_b: 0.0,
            sub_level: 0.36,
            unison_count: 7,
            unison_detune_cents: 26.0,
            unison_spread: 0.95,
            warp_mode: WarpMode::None,
            warp_amount: 0.0,
            filter_mode: SvfMode::Lp12,
            cutoff_hz: 3200.0,
            resonance: 1.2,
            env_to_cutoff: 6500.0,
            lfo_to_pos: 0.08,
            lfo_rate_hz: 0.45,
            drive: 1.6,
            amp_adsr: [0.006, 0.32, 0.80, 0.45],
            mod_adsr: [0.008, 0.40, 0.35, 0.35],
            chorus_mix: 0.34,
            delay_mix: 0.18,
            plate_mix: 0.34,
            plate_size: 0.76,
            plate_damp: 0.32,
        }
    }

    /// Snappy crystalline mallet pluck.
    pub fn crystal_pluck() -> Self {
        Self {
            table_a: WaveTableKind::Chime,
            table_b: WaveTableKind::Bloom,
            pos_a: 0.65,
            pos_b: 0.20,
            level_a: 0.74,
            level_b: 0.40,
            semi_b: 12.0,
            sub_level: 0.10,
            unison_count: 3,
            unison_detune_cents: 10.0,
            unison_spread: 0.65,
            warp_mode: WarpMode::FmFromB,
            warp_amount: 0.35,
            filter_mode: SvfMode::Lp12,
            cutoff_hz: 1450.0,
            resonance: 1.8,
            env_to_cutoff: 7600.0,
            lfo_to_pos: 0.15,
            lfo_rate_hz: 1.2,
            drive: 1.65,
            amp_adsr: [0.002, 0.34, 0.16, 0.38],
            mod_adsr: [0.002, 0.16, 0.0, 0.20],
            chorus_mix: 0.20,
            delay_mix: 0.34,
            plate_mix: 0.36,
            plate_size: 0.72,
            plate_damp: 0.28,
        }
    }

    /// Formant-swept synthetic choir pad.
    pub fn vocal_choir() -> Self {
        Self {
            table_a: WaveTableKind::Vox,
            table_b: WaveTableKind::Vox,
            pos_a: 0.30,
            pos_b: 0.72,
            level_a: 0.70,
            level_b: 0.60,
            semi_b: 0.0,
            sub_level: 0.12,
            unison_count: 5,
            unison_detune_cents: 18.0,
            unison_spread: 0.85,
            warp_mode: WarpMode::Bend,
            warp_amount: 0.18,
            filter_mode: SvfMode::Bp12,
            cutoff_hz: 1450.0,
            resonance: 1.6,
            env_to_cutoff: 1800.0,
            lfo_to_pos: 0.55,
            lfo_rate_hz: 0.28,
            drive: 1.15,
            amp_adsr: [0.55, 0.90, 0.82, 1.40],
            mod_adsr: [0.65, 1.00, 0.55, 1.20],
            chorus_mix: 0.42,
            delay_mix: 0.18,
            plate_mix: 0.52,
            plate_size: 0.88,
            plate_damp: 0.35,
        }
    }

    /// Deep modulated sub wobble bass.
    pub fn sub_wobble() -> Self {
        Self {
            table_a: WaveTableKind::Bloom,
            table_b: WaveTableKind::Prime,
            pos_a: 0.55,
            pos_b: 0.40,
            level_a: 0.75,
            level_b: 0.42,
            semi_b: -12.0,
            sub_level: 0.68,
            unison_count: 3,
            unison_detune_cents: 12.0,
            unison_spread: 0.40,
            warp_mode: WarpMode::Asym,
            warp_amount: 0.55,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 260.0,
            resonance: 3.4,
            env_to_cutoff: 2400.0,
            lfo_to_pos: 0.65,
            lfo_rate_hz: 3.2,
            drive: 3.4,
            amp_adsr: [0.005, 0.30, 0.85, 0.18],
            mod_adsr: [0.015, 0.35, 0.45, 0.18],
            chorus_mix: 0.08,
            delay_mix: 0.06,
            plate_mix: 0.08,
            plate_size: 0.38,
            plate_damp: 0.62,
        }
    }

    /// Aggressive windowed-sync solo lead.
    pub fn sync_screamer() -> Self {
        Self {
            table_a: WaveTableKind::Prime,
            table_b: WaveTableKind::Bloom,
            pos_a: 0.22,
            pos_b: 0.80,
            level_a: 0.82,
            level_b: 0.32,
            semi_b: 7.0,
            sub_level: 0.24,
            unison_count: 3,
            unison_detune_cents: 14.0,
            unison_spread: 0.60,
            warp_mode: WarpMode::WindowedSync,
            warp_amount: 0.62,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 1600.0,
            resonance: 2.8,
            env_to_cutoff: 6000.0,
            lfo_to_pos: 0.20,
            lfo_rate_hz: 2.4,
            drive: 3.2,
            amp_adsr: [0.005, 0.20, 0.78, 0.28],
            mod_adsr: [0.006, 0.25, 0.30, 0.22],
            chorus_mix: 0.18,
            delay_mix: 0.28,
            plate_mix: 0.24,
            plate_size: 0.62,
            plate_damp: 0.42,
        }
    }

    /// Bell-like FM-warped electric keys.
    pub fn fm_bell_keys() -> Self {
        Self {
            table_a: WaveTableKind::Chime,
            table_b: WaveTableKind::Chime,
            pos_a: 0.42,
            pos_b: 0.18,
            level_a: 0.68,
            level_b: 0.44,
            semi_b: 12.0,
            sub_level: 0.15,
            unison_count: 3,
            unison_detune_cents: 7.0,
            unison_spread: 0.55,
            warp_mode: WarpMode::FmFromB,
            warp_amount: 0.48,
            filter_mode: SvfMode::Lp12,
            cutoff_hz: 2400.0,
            resonance: 1.1,
            env_to_cutoff: 4500.0,
            lfo_to_pos: 0.10,
            lfo_rate_hz: 0.6,
            drive: 1.0,
            amp_adsr: [0.004, 0.65, 0.32, 0.60],
            mod_adsr: [0.002, 0.32, 0.12, 0.35],
            chorus_mix: 0.28,
            delay_mix: 0.22,
            plate_mix: 0.34,
            plate_size: 0.70,
            plate_damp: 0.34,
        }
    }

    /// Bright rhythmic arpeggiator synth.
    pub fn cosmic_arp() -> Self {
        Self {
            table_a: WaveTableKind::Bloom,
            table_b: WaveTableKind::Chime,
            pos_a: 0.72,
            pos_b: 0.45,
            level_a: 0.70,
            level_b: 0.50,
            semi_b: 12.0,
            sub_level: 0.22,
            unison_count: 5,
            unison_detune_cents: 15.0,
            unison_spread: 0.80,
            warp_mode: WarpMode::Bend,
            warp_amount: 0.42,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 1150.0,
            resonance: 2.6,
            env_to_cutoff: 6400.0,
            lfo_to_pos: 0.32,
            lfo_rate_hz: 1.8,
            drive: 1.9,
            amp_adsr: [0.003, 0.24, 0.22, 0.26],
            mod_adsr: [0.003, 0.15, 0.05, 0.18],
            chorus_mix: 0.24,
            delay_mix: 0.38,
            plate_mix: 0.30,
            plate_size: 0.74,
            plate_damp: 0.36,
        }
    }

    /// Evolving dark cinematic drone.
    pub fn dark_drone() -> Self {
        Self {
            table_a: WaveTableKind::Vox,
            table_b: WaveTableKind::Prime,
            pos_a: 0.18,
            pos_b: 0.62,
            level_a: 0.66,
            level_b: 0.54,
            semi_b: -12.0,
            sub_level: 0.45,
            unison_count: 7,
            unison_detune_cents: 30.0,
            unison_spread: 0.92,
            warp_mode: WarpMode::Asym,
            warp_amount: 0.30,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 480.0,
            resonance: 2.4,
            env_to_cutoff: 1400.0,
            lfo_to_pos: 0.60,
            lfo_rate_hz: 0.16,
            drive: 2.1,
            amp_adsr: [0.85, 1.20, 0.86, 1.80],
            mod_adsr: [0.95, 1.40, 0.60, 1.60],
            chorus_mix: 0.40,
            delay_mix: 0.26,
            plate_mix: 0.56,
            plate_size: 0.90,
            plate_damp: 0.45,
        }
    }

    /// Warm polyphonic wavetable brass.
    pub fn velvet_brass() -> Self {
        Self {
            table_a: WaveTableKind::Bloom,
            table_b: WaveTableKind::Prime,
            pos_a: 0.68,
            pos_b: 0.12,
            level_a: 0.72,
            level_b: 0.48,
            semi_b: 0.0,
            sub_level: 0.20,
            unison_count: 5,
            unison_detune_cents: 14.0,
            unison_spread: 0.70,
            warp_mode: WarpMode::Bend,
            warp_amount: 0.16,
            filter_mode: SvfMode::Lp24,
            cutoff_hz: 620.0,
            resonance: 1.5,
            env_to_cutoff: 4200.0,
            lfo_to_pos: 0.14,
            lfo_rate_hz: 0.55,
            drive: 1.7,
            amp_adsr: [0.045, 0.38, 0.76, 0.36],
            mod_adsr: [0.065, 0.45, 0.42, 0.32],
            chorus_mix: 0.22,
            delay_mix: 0.14,
            plate_mix: 0.28,
            plate_size: 0.66,
            plate_damp: 0.42,
        }
    }
}

/// Pure-Rust in-place radix-2 IFFT (used only during init to build band-limited mipmaps).
fn ifft_radix2(re: &mut [f32; WT_SIZE], im: &mut [f32; WT_SIZE]) {
    let n = WT_SIZE;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = TAU / len as f32; // +TAU for inverse FFT
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let mut i = 0;
        while i < n {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// 9-level FFT band-limited mip-mapped wavetable (16 morphable frames x 2048 samples).
#[derive(Clone)]
pub struct Wavetable {
    // Heap-allocated ONCE at init; read-only & zero-alloc on audio thread.
    // Indexed as `data[((mip * WT_FRAMES) + frame) * WT_SIZE + sample]`
    data: Vec<f32>,
}

impl Wavetable {
    /// Build a 9-mip-level band-limited wavetable from procedural harmonic spectra.
    pub fn build(kind: WaveTableKind) -> Self {
        let mut data = vec![0.0_f32; WT_MIPS * WT_FRAMES * WT_SIZE];
        let mut re = [0.0_f32; WT_SIZE];
        let mut im = [0.0_f32; WT_SIZE];

        // Generate base harmonic spectra (up to 512 harmonics) for each of the 16 frames
        let mut base_spec = vec![[0.0_f32; 513]; WT_FRAMES];
        for f in 0..WT_FRAMES {
            let u = f as f32 / (WT_FRAMES - 1) as f32;
            for h in 1..=512usize {
                let hf = h as f32;
                let amp = match kind {
                    WaveTableKind::Prime => {
                        // Morphs: pure saw -> PWM-like -> hollow odd -> bright octave saw
                        let saw = 1.0 / hf;
                        let odd = if h & 1 == 1 { 1.35 / hf } else { 0.0 };
                        let oct = if h % 2 == 0 { 1.2 / hf } else { 0.35 / hf };
                        if u < 0.5 {
                            let t = u * 2.0;
                            saw * (1.0 - t) + odd * t
                        } else {
                            let t = (u - 0.5) * 2.0;
                            odd * (1.0 - t) + oct * t
                        }
                    }
                    WaveTableKind::Bloom => {
                        // Warm sine -> triangle -> rich brass -> bright formant
                        let slope = 2.6 - 1.75 * u;
                        let formant = 1.0 + 1.8 * u * (-((hf - (3.0 + 10.0 * u)) / 3.2).powi(2)).exp();
                        formant / hf.powf(slope)
                    }
                    WaveTableKind::Chime => {
                        // Metallic crystalline harmonics with morphing cluster peaks
                        let peak1 = (-((hf - (2.0 + 5.0 * u)) / 1.5).powi(2)).exp();
                        let peak2 = (-((hf - (7.0 + 14.0 * u)) / 2.2).powi(2)).exp();
                        (0.65 / hf.powf(1.25)) + 0.45 * peak1 + 0.35 * peak2
                    }
                    WaveTableKind::Vox => {
                        // Vowel formants (OO -> OH -> AH -> EH -> EE)
                        let f1 = 2.5 + 4.0 * u;
                        let f2 = 6.0 + 18.0 * u;
                        let g1 = (-((hf - f1) / 1.8).powi(2)).exp();
                        let g2 = 0.75 * (-((hf - f2) / 3.0).powi(2)).exp();
                        (g1 + g2 + 0.12 / hf) / hf.powf(0.45)
                    }
                };
                base_spec[f][h] = amp;
            }
        }

        // Render all 9 band-limited mip levels via inverse FFT
        for f in 0..WT_FRAMES {
            // Normalize frame using mip 0 peak so all frames/mips stay loudness-consistent
            let mut norm_scale = 1.0_f32;
            for mip in 0..WT_MIPS {
                let max_h = (512usize >> mip).max(1);
                re.fill(0.0);
                im.fill(0.0);
                for h in 1..=max_h {
                    // Sine phase (imaginary bin) + tight 6% cosine Gibbs rolloff near top harmonic
                    let roll_start = 0.94 * max_h as f32;
                    let roll = if max_h > 2 && (h as f32) > roll_start {
                        let t = (h as f32 - roll_start) / (0.06 * max_h as f32).max(1.0);
                        0.5 * (1.0 + (core::f32::consts::PI * t.clamp(0.0, 1.0)).cos())
                    } else {
                        1.0
                    };
                    let mag = base_spec[f][h] * roll;
                    im[h] = -mag;
                    im[WT_SIZE - h] = mag;
                }
                ifft_radix2(&mut re, &mut im);
                if mip == 0 {
                    let peak = re.iter().fold(1e-6_f32, |m, &v| m.max(v.abs()));
                    norm_scale = 0.95 / peak;
                }
                let base = ((mip * WT_FRAMES) + f) * WT_SIZE;
                for i in 0..WT_SIZE {
                    data[base + i] = re[i] * norm_scale;
                }
            }
        }

        Self { data }
    }

    #[inline]
    fn sample_mip_frame(&self, mip: usize, frame: usize, phase: f32) -> f32 {
        let p = (phase - phase.floor()) * WT_SIZE as f32;
        let i0 = (p as usize) & WT_MASK;
        let im1 = i0.wrapping_sub(1) & WT_MASK;
        let i1 = (i0 + 1) & WT_MASK;
        let i2 = (i0 + 2) & WT_MASK;
        let t = p - p.floor();
        let base = ((mip * WT_FRAMES) + frame) * WT_SIZE;
        let y0 = self.data[base + im1];
        let y1 = self.data[base + i0];
        let y2 = self.data[base + i1];
        let y3 = self.data[base + i2];
        // 4-point Catmull-Rom / Hermite cubic interpolation
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * t + c2) * t + c1) * t + c0
    }

    /// Band-limited read with continuous frame morphing AND crossfaded mip-level transitions.
    /// `dt` is instantaneous phase increment (`freq_hz / sample_rate`).
    #[inline]
    pub fn read(&self, phase: f32, pos_norm: f32, dt: f32) -> f32 {
        // Strict Nyquist guard: `max_h(mip) = 512 >> mip`.
        // Adding +1.0 ensures `max_h(m0) * dt <= 0.475` for all `m0 = floor(raw_mip)`,
        // while `m_frac = raw_mip - m0` smoothly traverses `0.0 -> 1.0` across each octave.
        let raw_mip = ((512.0 * dt.max(1e-6) / 0.475).log2() + 1.0).clamp(0.0, (WT_MIPS - 1) as f32);
        let m0 = raw_mip.floor() as usize;
        let m1 = (m0 + 1).min(WT_MIPS - 1);
        let m_frac = raw_mip - m0 as f32;

        let f_pos = pos_norm.clamp(0.0, 1.0) * (WT_FRAMES - 1) as f32;
        let f0 = f_pos as usize;
        let f1 = (f0 + 1).min(WT_FRAMES - 1);
        let f_frac = f_pos - f0 as f32;

        let v00 = self.sample_mip_frame(m0, f0, phase);
        let v01 = self.sample_mip_frame(m0, f1, phase);
        let vm0 = v00 + f_frac * (v01 - v00);

        if m0 == m1 || m_frac < 1e-4 {
            return vm0;
        }
        let v10 = self.sample_mip_frame(m1, f0, phase);
        let v11 = self.sample_mip_frame(m1, f1, phase);
        let vm1 = v10 + f_frac * (v11 - v10);
        vm0 + m_frac * (vm1 - vm0)
    }
}

/// Sample-rate-invariant ADSR Envelope Generator.
#[derive(Debug, Clone, Copy)]
struct Adsr {
    stage: u8, // 0=idle, 1=attack, 2=decay, 3=sustain, 4=release
    level: f32,
}

impl Adsr {
    const fn new() -> Self {
        Self { stage: 0, level: 0.0 }
    }

    fn trigger(&mut self) {
        self.stage = 1;
    }

    fn release(&mut self) {
        if self.stage != 0 {
            self.stage = 4;
        }
    }

    fn reset(&mut self) {
        self.stage = 0;
        self.level = 0.0;
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != 0
    }

    #[inline]
    fn next(&mut self, adsr: [f32; 4], sample_rate: f32) -> f32 {
        match self.stage {
            1 => {
                // Fast concave analog RC attack charging asymptotically toward 1.25
                // (hits 1.0 in exact nominal attack time `adsr[0]` with snappy leading edge)
                let tau = adsr[0].max(0.001) * sample_rate;
                let c = 1.0 - (-1.61 / tau).exp();
                self.level += c * (1.25 - self.level);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = 2;
                }
            }
            2 => {
                let c = 1.0 - (-4.6 / (adsr[1].max(0.002) * sample_rate)).exp();
                self.level += c * (adsr[2] - self.level);
                if (self.level - adsr[2]).abs() < 1e-4 {
                    self.level = adsr[2];
                    self.stage = 3;
                }
            }
            3 => {
                self.level = adsr[2];
            }
            4 => {
                let c = 1.0 - (-5.5 / (adsr[3].max(0.004) * sample_rate)).exp();
                self.level *= 1.0 - c;
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = 0;
                }
            }
            _ => self.level = 0.0,
        }
        self.level
    }
}

#[derive(Clone)]
struct WtVoice {
    active: bool,
    sleep_gate: VoiceSleepGate,
    note: u8,
    age: u64,
    velocity: f32,
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
    phase_a: [f32; MAX_UNISON],
    phase_b: [f32; MAX_UNISON],
    sub_osc: PolyBlepOsc,
    amp_env: Adsr,
    mod_env: Adsr,
    pre_drive_l: Adaa2Tanh,
    pre_drive_r: Adaa2Tanh,
    drive_l: Adaa2Tanh,
    drive_r: Adaa2Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl WtVoice {
    fn new(sample_rate: f32) -> Self {
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        sleep_gate.sleep_now();
        Self {
            active: false,
            sleep_gate,
            note: 60,
            age: 0,
            velocity: 0.8,
            mpe_pressure: 0.0,
            mpe_pitch_offset: 0.0,
            mpe_timbre: 0.0,
            phase_a: [0.0; MAX_UNISON],
            phase_b: [0.0; MAX_UNISON],
            sub_osc: PolyBlepOsc::new(),
            amp_env: Adsr::new(),
            mod_env: Adsr::new(),
            pre_drive_l: Adaa2Tanh::new(),
            pre_drive_r: Adaa2Tanh::new(),
            drive_l: Adaa2Tanh::new(),
            drive_r: Adaa2Tanh::new(),
            dc_l: SrDcBlocker::new(sample_rate, 15.0),
            dc_r: SrDcBlocker::new(sample_rate, 15.0),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let was_asleep = self.sleep_gate.is_asleep();
        self.sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        if was_asleep {
            self.sleep_gate.sleep_now();
        }
        self.dc_l.set_sample_rate(sample_rate, 15.0);
        self.dc_r.set_sample_rate(sample_rate, 15.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.sleep_gate.sleep_now();
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
        self.phase_a.fill(0.0);
        self.phase_b.fill(0.0);
        self.sub_osc.reset();
        self.amp_env.reset();
        self.mod_env.reset();
        self.pre_drive_l.clear();
        self.pre_drive_r.clear();
        self.drive_l.clear();
        self.drive_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, rng: &mut DetRng) {
        self.active = true;
        self.sleep_gate.wake();
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
        // Spread unison initial phases deterministically to avoid initial comb spike
        for u in 0..MAX_UNISON {
            self.phase_a[u] = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
            self.phase_b[u] = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
        }
        self.amp_env.trigger();
        self.mod_env.trigger();
    }

    fn note_off(&mut self) {
        self.amp_env.release();
        self.mod_env.release();
    }
}

/// Stereo Chorus + Ping-Pong Delay + Modulated Plate Reverb FX Rack (zero alloc).
const FX_DELAY_BUF: usize = 131072; // > 680 ms even at 192 kHz!
const FX_DELAY_MASK: usize = FX_DELAY_BUF - 1;

#[derive(Clone)]
struct StudioFxRack {
    sample_rate: f32,
    chorus_l: Vec<f32>,
    chorus_r: Vec<f32>,
    chorus_idx: usize,
    chorus_lfo: f32,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    delay_idx: usize,
    plate: PlateReverb,
    master_drive_l: Adaa1Tanh,
    master_drive_r: Adaa1Tanh,
}

impl StudioFxRack {
    fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            chorus_l: vec![0.0; 8192],
            chorus_r: vec![0.0; 8192],
            chorus_idx: 0,
            chorus_lfo: 0.0,
            delay_l: vec![0.0; FX_DELAY_BUF],
            delay_r: vec![0.0; FX_DELAY_BUF],
            delay_idx: 0,
            plate: PlateReverb::new(sample_rate),
            master_drive_l: Adaa1Tanh::new(),
            master_drive_r: Adaa1Tanh::new(),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.plate.set_sample_rate(self.sample_rate);
    }

    fn clear(&mut self) {
        self.chorus_l.fill(0.0);
        self.chorus_r.fill(0.0);
        self.chorus_idx = 0;
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_idx = 0;
        self.plate.clear();
        self.master_drive_l.clear();
        self.master_drive_r.clear();
    }

    #[inline]
    fn read_lin(buf: &[f32], mask: usize, write_idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (mask - 2) as f32);
        let fl = d.floor();
        let i0 = write_idx.wrapping_sub(fl as usize) & mask;
        let i1 = write_idx.wrapping_sub(fl as usize + 1) & mask;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        chorus_mix: f32,
        delay_mix: f32,
        plate_mix: f32,
        plate_size: f32,
        plate_damp: f32,
    ) -> (f32, f32) {
        // 1. Modulated Stereo Chorus (sample-rate-invariant ms delays)
        self.chorus_lfo += 0.65 / self.sample_rate;
        if self.chorus_lfo >= 1.0 {
            self.chorus_lfo -= 1.0;
        }
        let s_l = (self.chorus_lfo * TAU).sin();
        let s_r = (self.chorus_lfo * TAU + 1.5708).sin();
        let c_del_l = (0.011 + 0.0035 * s_l) * self.sample_rate;
        let c_del_r = (0.013 + 0.0035 * s_r) * self.sample_rate;

        self.chorus_l[self.chorus_idx] = in_l;
        self.chorus_r[self.chorus_idx] = in_r;
        let ch_l = Self::read_lin(&self.chorus_l, 8191, self.chorus_idx, c_del_l);
        let ch_r = Self::read_lin(&self.chorus_r, 8191, self.chorus_idx, c_del_r);
        self.chorus_idx = (self.chorus_idx + 1) & 8191;

        let mut l = in_l * (1.0 - 0.35 * chorus_mix) + ch_l * chorus_mix;
        let mut r = in_r * (1.0 - 0.35 * chorus_mix) + ch_r * chorus_mix;

        // 2. Stereo Ping-Pong Delay (240 ms / 360 ms, sample-rate-invariant)
        let d_samps_l = (0.240 * self.sample_rate).min((FX_DELAY_BUF - 8) as f32);
        let d_samps_r = (0.360 * self.sample_rate).min((FX_DELAY_BUF - 8) as f32);
        let dl = Self::read_lin(&self.delay_l, FX_DELAY_MASK, self.delay_idx, d_samps_l);
        let dr = Self::read_lin(&self.delay_r, FX_DELAY_MASK, self.delay_idx, d_samps_r);
        self.delay_l[self.delay_idx] = l + dr * 0.38;
        self.delay_r[self.delay_idx] = r + dl * 0.38;
        self.delay_idx = (self.delay_idx + 1) & FX_DELAY_MASK;

        l += dl * delay_mix;
        r += dr * delay_mix;

        // 3. Modulated All-Pass Plate Reverb
        let (pl, pr) = self.plate.process(l, r, plate_size, plate_damp);
        l = l * (1.0 - 0.35 * plate_mix) + pl * plate_mix;
        r = r * (1.0 - 0.35 * plate_mix) + pr * plate_mix;

        // 4. Gentle ADAA1 master polish + safety limiter
        let ol = soft_limit(self.master_drive_l.process(l * 0.92));
        let or = soft_limit(self.master_drive_r.process(r * 0.92));
        (ol, or)
    }
}

/// Top-level 8-Voice Band-Limited Wavetable Synthesizer (`SYMP Wave`).
#[derive(Clone)]
pub struct SympWaveEngine {
    sample_rate: f32,
    preset: WavePreset,
    tables: [Wavetable; 4],
    voices: [WtVoice; MAX_VOICES],
    /// Two lockstep 4-wide stereo SIMD Cytomic ZDF-SVF banks (stage 1 + cascaded stage 2 for Lp24).
    simd_svf_l_s1: [SimdCytomicSvf4; 2],
    simd_svf_l_s2: [SimdCytomicSvf4; 2],
    simd_svf_r_s1: [SimdCytomicSvf4; 2],
    simd_svf_r_s2: [SimdCytomicSvf4; 2],
    voice_age_counter: u64,
    rng: DetRng,
    lfo_phase: f32,
    pitch_bend_semi: f32,
    tuning: TuningTable,
    cutoff_smoother: Smoother,
    pos_smoother: Smoother,
    drive_smoother: Smoother,
    master_gain: f32,
    fx: StudioFxRack,
    air_lp_l: f32,
    air_lp_r: f32,
}

impl SympWaveEngine {
    pub fn new(sample_rate: f32, preset: WavePreset) -> Self {
        let sr = sample_rate.max(8000.0);
        let tables = [
            Wavetable::build(WaveTableKind::Prime),
            Wavetable::build(WaveTableKind::Bloom),
            Wavetable::build(WaveTableKind::Chime),
            Wavetable::build(WaveTableKind::Vox),
        ];
        let voices = core::array::from_fn(|_| WtVoice::new(sr));
        Self {
            sample_rate: sr,
            preset,
            tables,
            voices,
            simd_svf_l_s1: [SimdCytomicSvf4::new(); 2],
            simd_svf_l_s2: [SimdCytomicSvf4::new(); 2],
            simd_svf_r_s1: [SimdCytomicSvf4::new(); 2],
            simd_svf_r_s2: [SimdCytomicSvf4::new(); 2],
            voice_age_counter: 0,
            rng: DetRng::new(0x5754_5359_4D50_0001),
            lfo_phase: 0.0,
            pitch_bend_semi: 0.0,
            tuning: TuningTable::default(),
            cutoff_smoother: Smoother::new(preset.cutoff_hz, 8.0, sr),
            pos_smoother: Smoother::new(preset.pos_a, 10.0, sr),
            drive_smoother: Smoother::new(preset.drive, 8.0, sr),
            master_gain: 0.85,
            fx: StudioFxRack::new(sr),
            air_lp_l: 0.0,
            air_lp_r: 0.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.cutoff_smoother.set_time_ms(8.0, self.sample_rate);
        self.pos_smoother.set_time_ms(10.0, self.sample_rate);
        self.drive_smoother.set_time_ms(8.0, self.sample_rate);
        for v in &mut self.voices {
            v.set_sample_rate(self.sample_rate);
        }
        self.fx.set_sample_rate(self.sample_rate);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        for b in 0..2 {
            self.simd_svf_l_s1[b].clear();
            self.simd_svf_l_s2[b].clear();
            self.simd_svf_r_s1[b].clear();
            self.simd_svf_r_s2[b].clear();
        }
        self.lfo_phase = 0.0;
        self.pitch_bend_semi = 0.0;
        self.cutoff_smoother.reset(self.preset.cutoff_hz);
        self.pos_smoother.reset(self.preset.pos_a);
        self.drive_smoother.reset(self.preset.drive);
        self.fx.clear();
        self.air_lp_l = 0.0;
        self.air_lp_r = 0.0;
        self.rng = DetRng::new(0x5754_5359_4D50_0001);
        self.voice_age_counter = 0;
    }

    pub fn set_cutoff_hz(&mut self, hz: f32) {
        let clamped = hz.clamp(30.0, 18_000.0);
        self.preset.cutoff_hz = clamped;
        self.cutoff_smoother.set_target(clamped);
    }

    pub fn set_pos_a(&mut self, pos: f32) {
        let clamped = pos.clamp(0.0, 1.0);
        self.preset.pos_a = clamped;
        self.pos_smoother.set_target(clamped);
    }

    pub fn set_drive(&mut self, drive: f32) {
        let clamped = drive.clamp(0.5, 8.0);
        self.preset.drive = clamped;
        self.drive_smoother.set_target(clamped);
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.sleep_gate.is_asleep())
            .count()
    }

    pub fn load_wave_preset(&mut self, preset: WavePreset) {
        self.preset = preset;
        self.cutoff_smoother.reset(preset.cutoff_hz);
        self.pos_smoother.reset(preset.pos_a);
        self.drive_smoother.reset(preset.drive);
    }

    #[inline]
    fn warp_phase(phase: f32, mode: WarpMode, amount: f32, mod_sig: f32) -> (f32, f32) {
        let amt = amount.clamp(0.0, 1.0);
        match mode {
            WarpMode::None => (phase, 1.0),
            WarpMode::Bend => {
                // Smooth symmetric phase bend (no discontinuity, stays band-limited).
                // Peak phase derivative: d/dp [p + 0.18 * amt * sin(2*pi*p)] <= 1 + 0.18*2*pi*amt (~1.131*amt).
                let p = phase + 0.18 * amt * (phase * TAU).sin();
                (p, 1.0 + 1.15 * amt)
            }
            WarpMode::Asym => {
                // Peak phase derivative: d/dp [p^(1 + 1.5*amt)] <= 1 + 1.5*amt at p = 1.
                let p = phase.powf(1.0 + 1.5 * amt);
                (p, 1.0 + 1.50 * amt)
            }
            WarpMode::WindowedSync => {
                let ratio = 1.0 + 3.0 * amt;
                let p = (phase * ratio) % 1.0;
                // Hann window suppresses hard-sync wrap discontinuity cleanly
                (p, ratio)
            }
            WarpMode::FmFromB => {
                let p = phase + 0.22 * amt * mod_sig;
                (p, 1.0 + 2.5 * amt)
            }
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter += 1;
                let age = self.voice_age_counter;
                // Pick free voice, or steal oldest voice
                let mut slot = 0usize;
                let mut oldest_age = u64::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active || v.sleep_gate.is_asleep() {
                        slot = i;
                        break;
                    }
                    if v.age < oldest_age {
                        oldest_age = v.age;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, &mut self.rng);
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
            SympEventKind::PolyPressure { note, pressure } => {
                let p = pressure.clamp(0.0, 1.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_pressure = p;
                    }
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                let st = semitones.clamp(-48.0, 48.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_pitch_offset = st;
                    }
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                let t = value.clamp(-1.0, 1.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_timbre = t;
                    }
                }
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 | 74 => {
                    let hz = 120.0 * (12_000.0 / 120.0_f32).powf(value.clamp(0.0, 1.0));
                    self.set_cutoff_hz(hz);
                }
                11 => self.set_pos_a(value),
                _ => {}
            },
            _ => {}
        }
    }

    /// Zero-allocation, sample-accurate polyphonic audio rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let unison_n = self.preset.unison_count.clamp(1, MAX_UNISON);
        let unison_gain = 1.0 / (unison_n as f32).sqrt();

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let base_cutoff = self.cutoff_smoother.next();
            let base_pos_a = self.pos_smoother.next();
            let drive = self.drive_smoother.next();

            self.lfo_phase += self.preset.lfo_rate_hz / self.sample_rate;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();
            let pos_a = (base_pos_a + lfo * self.preset.lfo_to_pos * 0.5).clamp(0.0, 1.0);
            let pos_b = (self.preset.pos_b - lfo * self.preset.lfo_to_pos * 0.35).clamp(0.0, 1.0);

            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;
            let inv_drive_sqrt = 1.0 / drive.sqrt();
            let q1 = self.preset.resonance.clamp(0.5, 18.0);
            let q2 = 0.7071 + 0.18 * (q1 - 0.7071).max(0.0);
            let bp_makeup = if self.preset.filter_mode == SvfMode::Bp12 { 1.65 } else { 1.0 };

            // Process 8 voices as 2 lockstep 4-wide stereo SIMD banks (skipping completely asleep banks).
            for bank in 0..2usize {
                let base_v = bank * 4;
                let bank_has_active = (0..4).any(|lane| {
                    let v = &self.voices[base_v + lane];
                    v.active && !v.sleep_gate.is_asleep()
                });
                if !bank_has_active {
                    for lane in 0..4 {
                        self.voices[base_v + lane].active = false;
                    }
                    continue;
                }

                let mut lane_active = [false; 4];
                let mut lane_amp = [0.0_f32; 4];
                let mut lane_pre_l = [0.0_f32; 4];
                let mut lane_pre_r = [0.0_f32; 4];
                let mut lane_fc = [1000.0_f32; 4];
                let mut any_lane_active = false;

                for lane in 0..4usize {
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    if !v.active || v.sleep_gate.is_asleep() {
                        v.active = false;
                        continue;
                    }
                    let amp = v.amp_env.next(self.preset.amp_adsr, self.sample_rate);
                    let menv = v.mod_env.next(self.preset.mod_adsr, self.sample_rate);
                    if !v.amp_env.is_active() {
                        v.active = false;
                        v.sleep_gate.sleep_now();
                        continue;
                    }

                    lane_active[lane] = true;
                    lane_amp[lane] = amp;
                    any_lane_active = true;

                    let tuned_hz = self.tuning.note_to_hz(v.note);
                    let bend_semi = self.pitch_bend_semi + v.mpe_pitch_offset;
                    let base_freq = if bend_semi.abs() > 1e-6 {
                        tuned_hz * 2.0_f32.powf(bend_semi / 12.0)
                    } else {
                        tuned_hz
                    };
                    let v_pos_a = (pos_a + v.mpe_timbre * 0.5).clamp(0.0, 1.0);
                    let v_pos_b = (pos_b + v.mpe_timbre * 0.5).clamp(0.0, 1.0);

                    let mut vl = 0.0_f32;
                    let mut vr = 0.0_f32;

                    for u in 0..unison_n {
                        let spread_pos = if unison_n == 1 {
                            0.0
                        } else {
                            (u as f32 / (unison_n - 1) as f32) * 2.0 - 1.0
                        };
                        let detune_semi = (spread_pos * self.preset.unison_detune_cents) / 100.0;
                        let freq_a = if detune_semi.abs() > 1e-6 {
                            base_freq * 2.0_f32.powf(detune_semi / 12.0)
                        } else {
                            base_freq
                        };
                        let semi_b_off = self.preset.semi_b - detune_semi * 0.7;
                        let freq_b = if semi_b_off.abs() > 1e-6 {
                            base_freq * 2.0_f32.powf(semi_b_off / 12.0)
                        } else {
                            base_freq
                        };
                        let dt_a = (freq_a / self.sample_rate).clamp(1e-6, 0.47);
                        let dt_b = (freq_b / self.sample_rate).clamp(1e-6, 0.47);

                        let sb = self.tables[self.preset.table_b as usize].read(v.phase_b[u], v_pos_b, dt_b);
                        let (wp_a, speed_mul) = Self::warp_phase(
                            v.phase_a[u],
                            self.preset.warp_mode,
                            self.preset.warp_amount,
                            sb,
                        );
                        let mut sa = self.tables[self.preset.table_a as usize]
                            .read(wp_a, v_pos_a, (dt_a * speed_mul).min(0.47));
                        if self.preset.warp_mode == WarpMode::WindowedSync {
                            // Hann window removes hard-sync edge aliasing
                            sa *= 0.5 * (1.0 - (v.phase_a[u] * TAU).cos());
                        }

                        v.phase_a[u] += dt_a;
                        if v.phase_a[u] >= 1.0 {
                            v.phase_a[u] -= 1.0;
                        }
                        v.phase_b[u] += dt_b;
                        if v.phase_b[u] >= 1.0 {
                            v.phase_b[u] -= 1.0;
                        }

                        let osc_sum = (sa * self.preset.level_a + sb * self.preset.level_b) * unison_gain;
                        let pan = spread_pos * self.preset.unison_spread;
                        let gl = (0.5 * (1.0 - pan)).sqrt();
                        let gr = (0.5 * (1.0 + pan)).sqrt();
                        vl += osc_sum * gl;
                        vr += osc_sum * gr;
                    }

                    // Band-limited PolyBLEP Sub Oscillator (-1 octave) with subtle weight floor
                    let eff_sub = (self.preset.sub_level + 0.08).min(1.0);
                    let sub = v.sub_osc.next_sine(base_freq * 0.5, self.sample_rate) * eff_sub;
                    vl += sub * 0.707;
                    vr += sub * 0.707;

                    // Pre-filter ADAA2 analog mixer warmth before Cytomic ZDF-SVF
                    lane_pre_l[lane] = v.pre_drive_l.process(vl * 1.28) * 0.86;
                    lane_pre_r[lane] = v.pre_drive_r.process(vr * 1.28) * 0.86;

                    let mpe_cut_mul = if v.mpe_pressure > 1e-6 || v.mpe_timbre.abs() > 1e-6 {
                        2.0_f32.powf(v.mpe_pressure * 1.5 + v.mpe_timbre * 1.0)
                    } else {
                        1.0
                    };
                    lane_fc[lane] =
                        ((base_cutoff + menv * self.preset.env_to_cutoff * v.velocity) * mpe_cut_mul)
                            .clamp(30.0, self.sample_rate * 0.42);
                }

                if !any_lane_active {
                    continue;
                }

                // Lockstep 4-wide stereo SIMD Cytomic ZDF-SVF filter bank
                let in_l = F32x4::from_array(lane_pre_l);
                let in_r = F32x4::from_array(lane_pre_r);
                self.simd_svf_l_s1[bank].set_params(lane_fc, [q1; 4], self.sample_rate);
                self.simd_svf_r_s1[bank].set_params(lane_fc, [q1; 4], self.sample_rate);
                let (fl_arr, fr_arr) = match self.preset.filter_mode {
                    SvfMode::Lp12 => (
                        self.simd_svf_l_s1[bank].process_lp(in_l).to_array(),
                        self.simd_svf_r_s1[bank].process_lp(in_r).to_array(),
                    ),
                    SvfMode::Lp24 => {
                        let lp1_l = self.simd_svf_l_s1[bank].process_lp(in_l);
                        let lp1_r = self.simd_svf_r_s1[bank].process_lp(in_r);
                        self.simd_svf_l_s2[bank].set_params(lane_fc, [q2; 4], self.sample_rate);
                        self.simd_svf_r_s2[bank].set_params(lane_fc, [q2; 4], self.sample_rate);
                        (
                            self.simd_svf_l_s2[bank].process_lp(lp1_l).to_array(),
                            self.simd_svf_r_s2[bank].process_lp(lp1_r).to_array(),
                        )
                    }
                    SvfMode::Bp12 => {
                        let mk = F32x4::splat(bp_makeup);
                        (
                            (self.simd_svf_l_s1[bank].process_bp(in_l) * mk).to_array(),
                            (self.simd_svf_r_s1[bank].process_bp(in_r) * mk).to_array(),
                        )
                    }
                    SvfMode::Hp12 => (
                        self.simd_svf_l_s1[bank].process_hp(in_l).to_array(),
                        self.simd_svf_r_s1[bank].process_hp(in_r).to_array(),
                    ),
                    SvfMode::Notch => {
                        let (ll, _, hl) = self.simd_svf_l_s1[bank].process_all(in_l);
                        let (lr, _, hr) = self.simd_svf_r_s1[bank].process_all(in_r);
                        ((ll + hl).to_array(), (lr + hr).to_array())
                    }
                };

                // Post-filter ADAA2 drive, DC blocker, VoiceSleepGate & stereo pan
                for lane in 0..4usize {
                    if !lane_active[lane] {
                        continue;
                    }
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    let amp = lane_amp[lane];
                    let dl = v.dc_l.process(v.drive_l.process(fl_arr[lane] * drive) * inv_drive_sqrt);
                    let dr = v.dc_r.process(v.drive_r.process(fr_arr[lane] * drive) * inv_drive_sqrt);

                    let g = amp * v.velocity * (1.0 + v.mpe_pressure * 0.35) * 0.62;
                    let v_pan = VOICE_PAN[v_idx];
                    let vl_out = dl * g * (1.0 - v_pan * 0.35);
                    let vr_out = dr * g * (1.0 + v_pan * 0.35);
                    let voice_peak = vl_out.abs().max(vr_out.abs());
                    if v.amp_env.stage == 1 {
                        v.sleep_gate.wake();
                    } else if v.amp_env.stage == 4 || amp <= 1e-4 {
                        if !v.sleep_gate.update_sample(voice_peak) {
                            v.active = false;
                            continue;
                        }
                    } else if voice_peak > v.sleep_gate.threshold() {
                        v.sleep_gate.wake();
                    }
                    mix_l += vl_out;
                    mix_r += vr_out;
                }
            }

            let (fx_l, fx_r) = self.fx.process(
                mix_l,
                mix_r,
                self.preset.chorus_mix,
                self.preset.delay_mix,
                self.preset.plate_mix,
                self.preset.plate_size,
                self.preset.plate_damp,
            );
            // Crisp top-end air shelf (~5.5 kHz) + calibrated master trim
            let air_c = 1.0 - (-TAU * 5500.0 / self.sample_rate).exp();
            self.air_lp_l += air_c * (fx_l - self.air_lp_l);
            self.air_lp_r += air_c * (fx_r - self.air_lp_r);
            let mg = self.master_gain * 1.36;
            out_l[i] = soft_limit((fx_l + (fx_l - self.air_lp_l) * 0.18) * mg);
            out_r[i] = soft_limit((fx_r + (fx_r - self.air_lp_r) * 0.18) * mg);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

const WAVE_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Table", "Osc", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Morph", "Osc", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(2, "Warp Mode", "Osc", 0.0, 4.0, 1.0, "", true),
    ParamSpec::new(3, "Warp Amt", "Osc", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(4, "Unison Voices", "Unison", 1.0, 7.0, 5.0, "", true),
    ParamSpec::new(5, "Detune", "Unison", 0.0, 50.0, 16.0, "ct", false),
    ParamSpec::new(6, "Spread", "Unison", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(7, "Filter Mode", "Filter", 0.0, 4.0, 1.0, "", true),
    ParamSpec::new(8, "Cutoff", "Filter", 30.0, 18000.0, 1850.0, "Hz", false),
    ParamSpec::new(9, "Resonance", "Filter", 0.5, 8.0, 2.2, "Q", false),
    ParamSpec::new(10, "Env Amt", "Filter", 0.0, 10000.0, 5200.0, "Hz", false),
    ParamSpec::new(11, "Drive", "Filter", 0.5, 8.0, 1.8, "x", false),
    ParamSpec::new(12, "Attack", "Amp Env", 0.001, 4.0, 0.008, "s", false),
    ParamSpec::new(13, "Decay", "Amp Env", 0.002, 4.0, 0.28, "s", false),
    ParamSpec::new(14, "Sustain", "Amp Env", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(15, "Release", "Amp Env", 0.004, 5.0, 0.35, "s", false),
    ParamSpec::new(16, "Chorus", "FX", 0.0, 1.0, 0.26, "", false),
    ParamSpec::new(17, "Delay", "FX", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(18, "Reverb", "FX", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(19, "Master", "Out", 0.0, 1.0, 0.85, "", false),
];

const WAVE_PRESETS: &[(&str, &str)] = &[
    ("Cyber Lead", "Lead"),
    ("Glass Pad", "Pad"),
    ("Acid Bass", "Bass"),
    ("Hyper Saw", "Lead"),
    ("Crystal Pluck", "Pluck"),
    ("Vocal Choir", "Pad"),
    ("Sub Wobble", "Bass"),
    ("Sync Screamer", "Lead"),
    ("FM Bell Keys", "Keys"),
    ("Cosmic Arp", "Arp"),
    ("Dark Drone", "Drone"),
    ("Velvet Brass", "Brass"),
];

impl SympInstrument for SympWaveEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.wave" }
    fn display_name(&self) -> &'static str { "SYMP Wave" }
    fn category(&self) -> &'static str { "Synth" }
    fn param_specs(&self) -> &'static [ParamSpec] { WAVE_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.table_a as u32 as f32,
            1 => self.preset.pos_a,
            2 => self.preset.warp_mode as u32 as f32,
            3 => self.preset.warp_amount,
            4 => self.preset.unison_count as f32,
            5 => self.preset.unison_detune_cents,
            6 => self.preset.unison_spread,
            7 => match self.preset.filter_mode {
                SvfMode::Lp12 => 0.0,
                SvfMode::Lp24 => 1.0,
                SvfMode::Bp12 => 2.0,
                SvfMode::Hp12 => 3.0,
                SvfMode::Notch => 4.0,
            },
            8 => self.preset.cutoff_hz,
            9 => self.preset.resonance,
            10 => self.preset.env_to_cutoff,
            11 => self.preset.drive,
            12 => self.preset.amp_adsr[0],
            13 => self.preset.amp_adsr[1],
            14 => self.preset.amp_adsr[2],
            15 => self.preset.amp_adsr[3],
            16 => self.preset.chorus_mix,
            17 => self.preset.delay_mix,
            18 => self.preset.plate_mix,
            19 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = WAVE_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.table_a = WaveTableKind::from_u32(v as u32),
            1 => self.set_pos_a(v),
            2 => self.preset.warp_mode = WarpMode::from_u32(v as u32),
            3 => self.preset.warp_amount = v,
            4 => self.preset.unison_count = (v as usize).clamp(1, MAX_UNISON),
            5 => self.preset.unison_detune_cents = v,
            6 => self.preset.unison_spread = v,
            7 => self.preset.filter_mode = match v as u32 {
                0 => SvfMode::Lp12,
                1 => SvfMode::Lp24,
                2 => SvfMode::Bp12,
                3 => SvfMode::Hp12,
                _ => SvfMode::Notch,
            },
            8 => self.set_cutoff_hz(v),
            9 => self.preset.resonance = v,
            10 => self.preset.env_to_cutoff = v,
            11 => self.set_drive(v),
            12 => self.preset.amp_adsr[0] = v,
            13 => self.preset.amp_adsr[1] = v,
            14 => self.preset.amp_adsr[2] = v,
            15 => self.preset.amp_adsr[3] = v,
            16 => self.preset.chorus_mix = v,
            17 => self.preset.delay_mix = v,
            18 => self.preset.plate_mix = v,
            19 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        WAVE_PRESETS.len() + crate::presets_imported::IMPORTED_WAVE_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let total = self.preset_count();
        let idx = index.min(total - 1);
        if idx < WAVE_PRESETS.len() {
            let (name, category) = WAVE_PRESETS[idx];
            PresetMeta { index: idx, name, category, author: "SYMP Factory" }
        } else {
            let (name, category) = crate::presets_imported::imported_wave_meta(idx - WAVE_PRESETS.len());
            PresetMeta { index: idx, name, category, author: "SYMP Open Bank" }
        }
    }

    fn load_preset(&mut self, index: usize) {
        let total = self.preset_count();
        let idx = index.min(total - 1);
        let p = if idx < WAVE_PRESETS.len() {
            match idx {
                0 => WavePreset::cyber_lead(),
                1 => WavePreset::glass_pad(),
                2 => WavePreset::acid_bass(),
                3 => WavePreset::hyper_saw(),
                4 => WavePreset::crystal_pluck(),
                5 => WavePreset::vocal_choir(),
                6 => WavePreset::sub_wobble(),
                7 => WavePreset::sync_screamer(),
                8 => WavePreset::fm_bell_keys(),
                9 => WavePreset::cosmic_arp(),
                10 => WavePreset::dark_drone(),
                _ => WavePreset::velvet_brass(),
            }
        } else {
            crate::presets_imported::imported_wave_preset(idx - WAVE_PRESETS.len())
        };
        self.load_wave_preset(p);
    }

    fn set_sample_rate(&mut self, sr: f32) { SympWaveEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympWaveEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympWaveEngine::process(self, events, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavetable_mip_transition_is_smooth_across_octave_boundary() {
        let wt = Wavetable::build(WaveTableKind::Prime);
        // Compute dt corresponding to raw_mip = 2.99 and raw_mip = 3.01:
        // raw_mip = log2(512 * dt / 0.475) + 1.0  =>  dt = 0.475 * 2^(raw_mip - 1.0) / 512.0
        let dt_for_mip = |raw_mip: f32| -> f32 { 0.475 * (raw_mip - 1.0).exp2() / 512.0 };
        let dt_below = dt_for_mip(2.99);
        let dt_at = dt_for_mip(3.00);
        let dt_above = dt_for_mip(3.01);

        let mut max_diff_below = 0.0_f32;
        let mut max_diff_above = 0.0_f32;
        let mut max_diff_span = 0.0_f32;
        for i in 0..256 {
            let phase = i as f32 / 256.0;
            let a = wt.read(phase, 0.0, dt_below);
            let b = wt.read(phase, 0.0, dt_at);
            let c = wt.read(phase, 0.0, dt_above);
            max_diff_below = max_diff_below.max((b - a).abs());
            max_diff_above = max_diff_above.max((c - b).abs());
            max_diff_span = max_diff_span.max((c - a).abs());
        }
        assert!(
            max_diff_below < 0.01 && max_diff_above < 0.01 && max_diff_span < 0.015,
            "Discontinuous timbre jump across raw_mip 2.99 -> 3.00 -> 3.01: \
             below={max_diff_below:.5}, above={max_diff_above:.5}, span={max_diff_span:.5}"
        );
    }

    #[test]
    fn voice_sleep_gate_sleeps_after_decay_and_wakes_on_note_on() {
        let mut preset = WavePreset::crystal_pluck();
        preset.amp_adsr = [0.002, 0.02, 0.0, 0.01]; // Zero-sustain pluck
        preset.chorus_mix = 0.0;
        preset.delay_mix = 0.0;
        preset.plate_mix = 0.0;

        let mut engine = Box::new(SympWaveEngine::new(48_000.0, preset));
        assert_eq!(engine.active_voice_count(), 0);

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];

        // Trigger note: wakes immediately and produces audible output
        engine.process(&note_on, &mut l, &mut r);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible attack");

        // Render ~250 ms without NoteOff: zero-sustain pluck must decay and sleep automatically
        for _ in 0..48 {
            engine.process(&[], &mut l, &mut r);
        }
        assert_eq!(
            engine.active_voice_count(),
            0,
            "Zero-sustain voice should be gated asleep after decay"
        );

        // Update sample rate while asleep, then trigger a new note to verify immediate wake
        engine.set_sample_rate(96_000.0);
        assert_eq!(engine.active_voice_count(), 0);
        engine.process(&note_on, &mut l, &mut r);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected immediate wake on NoteOn");
    }

    #[test]
    fn warp_phase_bend_and_asym_high_note_alias_controlled_zero_alloc() {
        // Verify peak-derivative upper bounds returned by warp_phase at amt = 0.8
        let amt = 0.8_f32;
        let (_, bend_mul) = SympWaveEngine::warp_phase(0.25, WarpMode::Bend, amt, 0.0);
        let (_, asym_mul) = SympWaveEngine::warp_phase(0.25, WarpMode::Asym, amt, 0.0);
        let (_, sync_mul) = SympWaveEngine::warp_phase(0.25, WarpMode::WindowedSync, amt, 0.0);
        let (_, fm_mul) = SympWaveEngine::warp_phase(0.25, WarpMode::FmFromB, amt, 1.0);
        assert!((bend_mul - (1.0 + 1.15 * amt)).abs() < 1e-6);
        assert!((asym_mul - (1.0 + 1.50 * amt)).abs() < 1e-6);
        assert!((sync_mul - (1.0 + 3.0 * amt)).abs() < 1e-6);
        assert!((fm_mul - (1.0 + 2.5 * amt)).abs() < 1e-6);

        // Render high note C6 (MIDI 84, ~1046.5 Hz) with Bend and Asym at amt = 0.8
        for (label, mode) in [("Bend", WarpMode::Bend), ("Asym", WarpMode::Asym)] {
            let mut preset = WavePreset::cyber_lead();
            preset.table_a = WaveTableKind::Prime;
            preset.pos_a = 0.0; // Saw-rich frame
            preset.level_a = 1.0;
            preset.level_b = 0.0;
            preset.sub_level = 0.0;
            preset.unison_count = 1;
            preset.warp_mode = mode;
            preset.warp_amount = amt;
            preset.cutoff_hz = 18_000.0;
            preset.resonance = 0.707;
            preset.env_to_cutoff = 0.0;
            preset.drive = 1.0;
            preset.chorus_mix = 0.0;
            preset.delay_mix = 0.0;
            preset.plate_mix = 0.0;
            preset.amp_adsr = [0.001, 0.05, 1.0, 0.05];

            let mut engine = Box::new(SympWaveEngine::new(48_000.0, preset));
            let note_on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 84, // C6
                    velocity: 0.9,
                },
            }];
            let mut l = [0.0_f32; 512];
            let mut r = [0.0_f32; 512];

            crate::tests::assert_zero_allocs(label, || {
                engine.process(&note_on, &mut l, &mut r);
                for _ in 0..8 {
                    engine.process(&[], &mut l, &mut r);
                }
            });

            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f32;
            let mut diff_sq = 0.0_f32;
            for i in 0..l.len() {
                assert!(
                    l[i].is_finite() && r[i].is_finite(),
                    "{label} C6 produced non-finite audio at sample {i}"
                );
                peak = peak.max(l[i].abs()).max(r[i].abs());
                sum_sq += l[i] * l[i];
                if i > 0 {
                    let d = l[i] - l[i - 1];
                    diff_sq += d * d;
                }
            }
            let rms = (sum_sq / l.len() as f32).sqrt();
            let hf_ratio = (diff_sq / sum_sq.max(1e-9)).sqrt();
            assert!(
                peak <= 1.0,
                "{label} C6 exceeded amplitude bound 1.0: peak={peak}"
            );
            assert!(
                rms > 0.02,
                "{label} C6 signal too quiet: rms={rms}"
            );
            // Alias-controlled check: sample-to-sample derivative RMS stays bounded (no Nyquist hash)
            assert!(
                hf_ratio < 1.25,
                "{label} C6 excessive high-frequency/aliasing energy: hf_ratio={hf_ratio:.4}"
            );
        }
    }

    fn estimate_fundamental_hz(samples: &[f32], sample_rate: f32) -> f32 {
        // Positive-going zero-crossing frequency estimator over steady-state window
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
    fn scl_microtuning_shifts_pitch_accurately() {
        let mut preset = WavePreset::cyber_lead();
        preset.table_a = WaveTableKind::Bloom;
        preset.pos_a = 0.0; // Warm sine-dominated frame
        preset.level_a = 1.0;
        preset.level_b = 0.0;
        preset.sub_level = 0.0;
        preset.unison_count = 1;
        preset.unison_detune_cents = 0.0;
        preset.warp_mode = WarpMode::None;
        preset.warp_amount = 0.0;
        preset.lfo_to_pos = 0.0;
        preset.cutoff_hz = 12_000.0;
        preset.resonance = 0.707;
        preset.env_to_cutoff = 0.0;
        preset.drive = 1.0;
        preset.chorus_mix = 0.0;
        preset.delay_mix = 0.0;
        preset.plate_mix = 0.0;
        preset.amp_adsr = [0.002, 0.05, 1.0, 0.05];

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
            let mut engine = Box::new(SympWaveEngine::new(sr, preset));
            if let Some(t) = tuning {
                engine.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            engine.process(&ev, &mut l, &mut r);
            estimate_fundamental_hz(&l, sr)
        };

        let hz_12tet = render_note_hz(None);
        let hz_ji = render_note_hz(Some(ji_table));

        // 12-TET MIDI 61 = 277.18 Hz; 5-limit JI degree 1 (9/8 above C4) = 294.33 Hz
        assert!(
            (hz_12tet - 277.18).abs() < 2.0,
            "expected ~277.18 Hz in 12-TET, got {hz_12tet:.2} Hz"
        );
        assert!(
            (hz_ji - 294.33).abs() < 2.0,
            "expected ~294.33 Hz in 5-limit JI (9/8), got {hz_ji:.2} Hz"
        );
    }

    #[test]
    fn mpe_per_note_expression_affects_only_targeted_voice() {
        let mut preset = WavePreset::cyber_lead();
        preset.table_a = WaveTableKind::Prime;
        preset.pos_a = 0.1;
        preset.level_a = 1.0;
        preset.level_b = 0.0;
        preset.sub_level = 0.0;
        preset.unison_count = 1;
        preset.unison_detune_cents = 0.0;
        preset.warp_mode = WarpMode::None;
        preset.lfo_to_pos = 0.0;
        preset.cutoff_hz = 600.0;
        preset.resonance = 0.8;
        preset.env_to_cutoff = 0.0;
        preset.drive = 1.0;
        preset.chorus_mix = 0.0;
        preset.delay_mix = 0.0;
        preset.plate_mix = 0.0;
        preset.amp_adsr = [0.002, 0.05, 1.0, 0.05];

        let sr = 48_000.0_f32;

        // 1. Voice-level isolation with 2 simultaneous notes + zero-alloc check
        let mut engine = Box::new(SympWaveEngine::new(sr, preset));
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("wave_mpe", || {
            engine.process(&events, &mut l, &mut r);
        });

        let v60 = engine.voices.iter().find(|v| v.active && v.note == 60).unwrap();
        let v67 = engine.voices.iter().find(|v| v.active && v.note == 67).unwrap();
        assert_eq!(v60.mpe_pitch_offset, 0.0);
        assert_eq!(v60.mpe_timbre, 0.0);
        assert_eq!(v60.mpe_pressure, 0.0);
        assert!((v67.mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((v67.mpe_timbre - 0.75).abs() < 1e-6);
        assert!((v67.mpe_pressure - 0.6).abs() < 1e-6);

        // 2. Audio-level isolation: MPE for note 67 does NOT alter note 60; MPE for note 60 DOES alter it
        let mut eng_base = Box::new(SympWaveEngine::new(sr, preset));
        let mut eng_other = Box::new(SympWaveEngine::new(sr, preset));
        let mut eng_target = Box::new(SympWaveEngine::new(sr, preset));

        let mut lb = vec![0.0_f32; 4096];
        let mut rb = vec![0.0_f32; 4096];
        let mut lo = vec![0.0_f32; 4096];
        let mut ro = vec![0.0_f32; 4096];
        let mut lt = vec![0.0_f32; 4096];
        let mut rt = vec![0.0_f32; 4096];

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

    #[test]
    fn wave_presets_have_punchy_rms_and_stereo_width_zero_alloc() {
        let sr = 48_000.0;
        let mut engine = Box::new(SympWaveEngine::new(sr, WavePreset::cyber_lead()));
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];

        let mut wide_count = 0usize;
        for preset_idx in 0..WAVE_PRESETS.len() {
            engine.load_preset(preset_idx);
            engine.reset();
            l.fill(0.0);
            r.fill(0.0);
            crate::tests::assert_zero_allocs("wave_preset_punch", || {
                engine.process(&chord, &mut l, &mut r);
            });

            let mut sum_sq = 0.0_f64;
            let mut side_sq = 0.0_f64;
            let mut mid_sq = 0.0_f64;
            let mut peak = 0.0_f32;
            for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && sr_s.is_finite());
                peak = peak.max(sl.abs()).max(sr_s.abs());
                sum_sq += 0.5 * ((sl as f64).powi(2) + (sr_s as f64).powi(2));
                let mid = 0.5 * (sl as f64 + sr_s as f64);
                let side = 0.5 * (sl as f64 - sr_s as f64);
                mid_sq += mid * mid;
                side_sq += side * side;
            }
            assert!(peak <= 1.0, "wave preset {preset_idx} clipped: peak={peak}");
            let rms = (sum_sq / l.len() as f64).sqrt();
            let rms_db = 20.0 * rms.max(1e-9).log10();
            assert!(
                rms_db > -22.0,
                "wave preset {preset_idx} ({}) too quiet: {rms_db:.2} dBFS",
                WAVE_PRESETS[preset_idx].0
            );
            let width = (side_sq / (mid_sq + 1e-12)).sqrt();
            if width > 0.05 {
                wide_count += 1;
            }
        }
        assert!(
            wide_count >= 10,
            "expected >=10/12 Wave factory presets with genuine stereo width, got {wide_count}"
        );
    }

    #[test]
    fn wave_simd_svf4_matches_scalar_cytomic_svf_within_1e4() {
        use crate::primitives::CytomicSvf;

        let sr = 48_000.0_f32;
        let cutoffs = [280.0_f32, 840.0, 2100.0, 5600.0];
        let q1 = 2.4_f32;
        let q2 = 0.7071 + 0.18 * (q1 - 0.7071);

        for mode in [
            SvfMode::Lp12,
            SvfMode::Lp24,
            SvfMode::Bp12,
            SvfMode::Hp12,
            SvfMode::Notch,
        ] {
            let mut scalar = [CytomicSvf::new(); 4];
            let mut simd1 = SimdCytomicSvf4::new();
            let mut simd2 = SimdCytomicSvf4::new();
            let mut max_err = 0.0_f32;

            crate::tests::assert_zero_allocs("wave_simd_svf4_parity", || {
                for i in 0..512usize {
                    let t = i as f32 / sr;
                    let x = [
                        (TAU * 110.0 * t).sin(),
                        (TAU * 261.6 * t).sin(),
                        (TAU * 587.3 * t).sin(),
                        (TAU * 1318.5 * t).sin(),
                    ];
                    let mut sc_out = [0.0_f32; 4];
                    for lane in 0..4 {
                        sc_out[lane] = scalar[lane].process(x[lane], cutoffs[lane], q1, mode, sr);
                    }

                    simd1.set_params(cutoffs, [q1; 4], sr);
                    let v0 = F32x4::from_array(x);
                    let simd_out = match mode {
                        SvfMode::Lp12 => simd1.process_lp(v0).to_array(),
                        SvfMode::Lp24 => {
                            let lp1 = simd1.process_lp(v0);
                            simd2.set_params(cutoffs, [q2; 4], sr);
                            simd2.process_lp(lp1).to_array()
                        }
                        SvfMode::Bp12 => simd1.process_bp(v0).to_array(),
                        SvfMode::Hp12 => simd1.process_hp(v0).to_array(),
                        SvfMode::Notch => {
                            let (lp, _, hp) = simd1.process_all(v0);
                            (lp + hp).to_array()
                        }
                    };

                    for lane in 0..4 {
                        max_err = max_err.max((sc_out[lane] - simd_out[lane]).abs());
                    }
                }
            });

            assert!(
                max_err < 1e-4,
                "SimdCytomicSvf4 diverged from scalar CytomicSvf on {mode:?}: max_err={max_err}"
            );
        }
    }
}
