// SPDX-License-Identifier: GPL-3.0-only
//! Six Clean-Room Eurorack DSP Engines for EuropaRack (`moan-modular`):
//! - `MacroOscillatorI` (27): 16 synthesis algorithms (`Harmonics`, `Timbre`, `Morph`)
//! - `MacroOscillatorII` (28): 16 pitched + percussion/noise models with internal Strike LPG
//! - `SympatheticModalResonator` (29): 4-voice polyphonic 64-mode (`SimdModalBank64`) resonator
//! - `PhysicalVoiceExciter` (30): Coupled Bow/Blow/Strike exciter + dispersive waveguide + body
//! - `TextureGranularI` (31): 4s stereo circular buffer, 32 Hann grains, Freeze, Feedback, Reverb
//! - `TextureGranularII` (32): Dual-tap stereo granular delay/freezer with LoFi/Tape/Crisp quality

extern crate alloc;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use symp_dsp::no_std_math::FloatExt;
use symp_dsp::primitives::{CytomicSvf, SvfMode};
use symp_dsp::simd_core::{F32x4, SimdModalBank64, SimdPolyBlep4};

use crate::math::{abs, cos, cv_to_freq, exp, exp2, powf, sin, soft_clip, PI, TWO_PI};
use crate::modules::{Module, ModuleKind, PortDesc};
use crate::signal::{PortKind, SignalBuffer, BLOCK_FRAMES, RATE};

// ============================================================================
// 27. MacroOscillatorI — 16-Algorithm Harmonic Macro Oscillator
// ============================================================================

pub struct MacroOscillatorI {
    model: u8,       // 0..=15
    tune_st: f32,    // -48..+48
    harmonics: f32,  // 0..1
    timbre: f32,     // 0..1
    morph: f32,      // 0..1
    fm_atten: f32,   // 0..1
    phase: f32,
    mod_phase: f32,
    sub_phase: f32,
    simd_bank: SimdPolyBlep4,
    svf1: CytomicSvf,
    svf2: CytomicSvf,
    rng: u32,
}

impl Default for MacroOscillatorI {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroOscillatorI {
    pub fn new() -> Self {
        Self {
            model: 0,
            tune_st: 0.0,
            harmonics: 0.5,
            timbre: 0.5,
            morph: 0.5,
            fm_atten: 0.25,
            phase: 0.0,
            mod_phase: 0.0,
            sub_phase: 0.0,
            simd_bank: SimdPolyBlep4::new(),
            svf1: CytomicSvf::new(),
            svf2: CytomicSvf::new(),
            rng: 0x3141_5927,
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        ((self.rng as i32 as f32) / 2_147_483_648.0).clamp(-1.0, 1.0)
    }

    #[inline]
    fn wrap(mut p: f32) -> f32 {
        p -= p.floor();
        if p >= 1.0 {
            p -= 1.0;
        } else if p < 0.0 {
            p += 1.0;
        }
        p
    }
}

const MO1_INPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 1, name: "Timbre CV", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Morph CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Harmonics CV", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "FM In", kind: PortKind::Audio },
];

const MO1_OUTPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "Main Out", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Aux/Sub Out", kind: PortKind::Audio },
];

impl Module for MacroOscillatorI {
    fn kind(&self) -> ModuleKind {
        ModuleKind::MacroOscillatorI
    }

    fn inputs(&self) -> &[PortDesc] {
        &MO1_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &MO1_OUTPUTS
    }

    fn param_count(&self) -> usize {
        6
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.model as f32,
            1 => self.tune_st,
            2 => self.harmonics,
            3 => self.timbre,
            4 => self.morph,
            5 => self.fm_atten,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.model = value.clamp(0.0, 15.0) as u8,
            1 => self.tune_st = value.clamp(-48.0, 48.0),
            2 => self.harmonics = value.clamp(0.0, 1.0),
            3 => self.timbre = value.clamp(0.0, 1.0),
            4 => self.morph = value.clamp(0.0, 1.0),
            5 => self.fm_atten = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.mod_phase = 0.0;
        self.sub_phase = 0.0;
        self.simd_bank.reset();
        self.svf1.clear();
        self.svf2.clear();
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 2 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;

        for f in 0..n {
            let pitch_cv = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let t_cv = if inputs.len() > 1 { inputs[1].get_cv(0, f) * 0.1 } else { 0.0 };
            let m_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.1 } else { 0.0 };
            let h_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 0.1 } else { 0.0 };
            let fm_in = if inputs.len() > 4 { inputs[4].get_audio(f)[0] } else { 0.0 };

            let harm = (self.harmonics + h_cv).clamp(0.0, 1.0);
            let timb = (self.timbre + t_cv).clamp(0.0, 1.0);
            let morp = (self.morph + m_cv).clamp(0.0, 1.0);

            let base_freq = cv_to_freq(pitch_cv + self.tune_st / 12.0).clamp(12.0, sr * 0.44);
            let fm_freq = (base_freq * (1.0 + fm_in * self.fm_atten * 4.0)).clamp(5.0, sr * 0.45);
            let dt = fm_freq / sr;

            self.phase = Self::wrap(self.phase + dt);
            self.sub_phase = Self::wrap(self.sub_phase + dt * 0.5);

            let (main_sig, aux_sig) = match self.model {
                0 => {
                    // Virtual Analog Dual Saw/Pulse
                    let det = 1.0 + (harm - 0.5) * 0.06;
                    self.mod_phase = Self::wrap(self.mod_phase + dt * det);
                    let saw1 = 2.0 * self.phase - 1.0;
                    let pw = 0.08 + morp * 0.84;
                    let sq2 = if self.mod_phase < pw { 1.0 } else { -1.0 };
                    let raw = saw1 * (1.0 - timb) + sq2 * timb;
                    (raw * 0.7, if self.sub_phase < 0.5 { 0.6 } else { -0.6 })
                }
                1 => {
                    // Waveshaper
                    let s = sin(self.phase * TWO_PI);
                    let drive = 1.0 + timb * 8.0;
                    let shaped = sin(s * drive + morp * sin(s * 3.0)) + harm * 0.3 * s;
                    (soft_clip(shaped), s * 0.7)
                }
                2 => {
                    // 2-Op FM
                    let ratio = 0.5 + (harm * 7.0).round() * 0.5;
                    self.mod_phase = Self::wrap(self.mod_phase + dt * ratio);
                    let mod_s = sin(self.mod_phase * TWO_PI + morp * 1.8 * sin(self.mod_phase * TWO_PI));
                    let car = sin(self.phase * TWO_PI + mod_s * timb * 6.0);
                    (car * 0.85, mod_s * 0.7)
                }
                3 => {
                    // Formant pulse train
                    let f_ratio = 1.0 + timb * 11.0;
                    let env = 1.0 - self.phase;
                    let main = sin(self.phase * TWO_PI * f_ratio) * env * env;
                    let sub = sin(self.phase * TWO_PI) * (0.5 + 0.5 * harm);
                    (soft_clip(main * (1.0 + morp) + sub * 0.3), sub * 0.7)
                }
                4 => {
                    // Additive Harmonic
                    let mut sum = 0.0_f32;
                    let tilt = 0.5 + harm * 1.5;
                    for k in 1..=8 {
                        let kf = k as f32;
                        let amp = (1.0 / powf(kf, tilt)) * (0.5 + 0.5 * cos(morp * PI * kf * 0.5));
                        sum += sin(self.phase * TWO_PI * kf * (1.0 + timb * 0.03 * kf)) * amp;
                    }
                    (soft_clip(sum * 0.65), sin(self.sub_phase * TWO_PI) * 0.6)
                }
                5 => {
                    // Wavetable / Morph (Sine -> Tri -> Fold -> Buzz)
                    let s1 = sin(self.phase * TWO_PI);
                    let s2 = if self.phase < 0.5 { 4.0 * self.phase - 1.0 } else { 3.0 - 4.0 * self.phase };
                    let s3 = sin(self.phase * TWO_PI * (1.0 + (timb * 4.0).floor()));
                    let s4 = 2.0 * self.phase - 1.0;
                    let m = morp * 3.0;
                    let w = if m < 1.0 {
                        s1 * (1.0 - m) + s2 * m
                    } else if m < 2.0 {
                        s2 * (2.0 - m) + s3 * (m - 1.0)
                    } else {
                        s3 * (3.0 - m) + s4 * (m - 2.0)
                    };
                    (soft_clip(w * (0.8 + harm * 0.8)), s1 * 0.65)
                }
                6 => {
                    // Chord (4-voice SIMD PolyBLEP chord)
                    let intervals = match (harm * 4.0) as usize {
                        0 => [1.0, 1.25, 1.5, 2.0],         // Major
                        1 => [1.0, 1.1892, 1.4983, 1.7818], // Minor 7
                        2 => [1.0, 1.3348, 1.4983, 2.0],    // Sus4
                        _ => [1.0, 1.25, 1.4983, 1.8877],   // Maj7
                    };
                    let freqs = F32x4::from_array([
                        fm_freq * intervals[0],
                        fm_freq * intervals[1],
                        fm_freq * intervals[2],
                        fm_freq * intervals[3],
                    ]);
                    let saws = self.simd_bank.next_saw(freqs, sr);
                    let mix = saws.horizontal_sum() * 0.28;
                    let filt = self.svf1.process(mix, (200.0 + timb * 8000.0).clamp(80.0, sr * 0.42), 0.8 + morp * 2.5, SvfMode::Lp12, sr);
                    (soft_clip(filt), soft_clip(mix))
                }
                7 => {
                    // Vowel formant
                    let f1 = 280.0 + timb * 520.0;
                    let f2 = 800.0 + morp * 1700.0;
                    let exc = 2.0 * self.phase - 1.0;
                    let v1 = self.svf1.process(exc, f1.clamp(120.0, sr * 0.4), 4.0 + harm * 6.0, SvfMode::Bp12, sr);
                    let v2 = self.svf2.process(exc, f2.clamp(200.0, sr * 0.4), 5.0 + harm * 6.0, SvfMode::Bp12, sr);
                    (soft_clip((v1 + v2 * 0.8) * 1.4), exc * 0.5)
                }
                8 => {
                    // Granular Cloud (phase-synced harmonic grain bursts)
                    let dens = 1.0 + harm * 6.0;
                    self.mod_phase = Self::wrap(self.mod_phase + dt * dens);
                    let win = 0.5 * (1.0 - cos(self.mod_phase * TWO_PI));
                    let grain = sin(self.phase * TWO_PI * (1.0 + timb * 5.0)) * win;
                    let sub = sin(self.phase * TWO_PI) * (1.0 - morp * 0.5);
                    (soft_clip(grain + sub * 0.4), win * 2.0 - 1.0)
                }
                9 => {
                    // Filtered Noise
                    let nz = self.next_noise();
                    let fc = (fm_freq * (0.5 + timb * 8.0)).clamp(60.0, sr * 0.43);
                    let bp = self.svf1.process(nz, fc, 1.5 + harm * 12.0, SvfMode::Bp12, sr);
                    let lp = self.svf2.process(nz, fc * 0.6, 0.8 + morp * 4.0, SvfMode::Lp12, sr);
                    (soft_clip(bp * 1.5), soft_clip(lp))
                }
                10 => {
                    // Twin Peak resonant oscillator
                    let exc = 2.0 * self.phase - 1.0;
                    let p1 = self.svf1.process(exc, (fm_freq * (1.0 + timb * 4.0)).clamp(80.0, sr * 0.42), 3.0 + harm * 8.0, SvfMode::Bp12, sr);
                    let p2 = self.svf2.process(exc, (fm_freq * (1.5 + morp * 6.0)).clamp(80.0, sr * 0.42), 3.0 + harm * 8.0, SvfMode::Bp12, sr);
                    (soft_clip((p1 + p2) * 1.2), soft_clip(p1 - p2))
                }
                11 => {
                    // Ring Mod
                    let ratio = 1.0 + harm * 7.0;
                    self.mod_phase = Self::wrap(self.mod_phase + dt * ratio);
                    let c = sin(self.phase * TWO_PI + morp * sin(self.phase * TWO_PI * 2.0));
                    let m = sin(self.mod_phase * TWO_PI);
                    let rm = c * m * timb + c * (1.0 - timb);
                    (soft_clip(rm), m * 0.7)
                }
                12 => {
                    // Phase Distortion
                    let knee = (0.5 - timb * 0.46).clamp(0.04, 0.5);
                    let pd = if self.phase < knee {
                        0.5 * (self.phase / knee)
                    } else {
                        0.5 + 0.5 * ((self.phase - knee) / (1.0 - knee))
                    };
                    let sig = cos(pd * TWO_PI) * (1.0 - harm * 0.3) + sin(pd * TWO_PI * (1.0 + morp * 3.0)) * harm * 0.5;
                    (soft_clip(sig), sin(self.phase * TWO_PI) * 0.6)
                }
                13 => {
                    // Sub-Harmonic (undertone series)
                    let div = (1.0 + (harm * 5.0).floor()).max(1.0);
                    self.mod_phase = Self::wrap(self.mod_phase + dt / div);
                    let sub_sq = if self.mod_phase < 0.5 { 1.0 } else { -1.0 };
                    let main = (2.0 * self.phase - 1.0) * (1.0 - morp) + sub_sq * morp;
                    let filt = self.svf1.process(main, (fm_freq * (1.0 + timb * 6.0)).clamp(80.0, sr * 0.42), 1.0, SvfMode::Lp12, sr);
                    (soft_clip(filt), sub_sq * 0.7)
                }
                14 => {
                    // Folded Triangle
                    let tri = if self.phase < 0.5 { 4.0 * self.phase - 1.0 } else { 3.0 - 4.0 * self.phase };
                    let folded = sin(tri * (1.0 + timb * 8.0) + morp * 1.5);
                    let out = folded * (1.0 - harm * 0.4) + tri * harm * 0.4;
                    (soft_clip(out), tri * 0.7)
                }
                _ => {
                    // 15: Swarmed Saw (4 detuned PolyBLEP saws)
                    let spread = 0.004 + timb * 0.045;
                    let freqs = F32x4::from_array([
                        fm_freq * (1.0 - spread * 1.5),
                        fm_freq * (1.0 - spread * 0.5),
                        fm_freq * (1.0 + spread * 0.5),
                        fm_freq * (1.0 + spread * 1.5),
                    ]);
                    let saws = self.simd_bank.next_saw(freqs, sr);
                    let raw = saws.horizontal_sum() * 0.27;
                    let filt = self.svf1.process(raw, (180.0 + morp * 12000.0).clamp(80.0, sr * 0.43), 0.7 + harm * 3.0, SvfMode::Lp12, sr);
                    (soft_clip(filt), soft_clip(raw))
                }
            };

            outputs[0].set_audio_mono(f, main_sig);
            outputs[0].set_cv(0, f, main_sig * 5.0);
            outputs[1].set_audio_mono(f, aux_sig);
            outputs[1].set_cv(0, f, aux_sig * 5.0);
        }
    }
}

// ============================================================================
// 28. MacroOscillatorII — Dual-Engine Pitched + Percussion w/ Strike LPG
// ============================================================================

pub struct MacroOscillatorII {
    model: u8,      // 0..=7 pitched, 8..=15 percussion/noise
    tune_st: f32,
    harmonics: f32,
    timbre: f32,
    morph: f32,
    lpg_decay: f32, // 0..1
    phase: f32,
    mod_phase: f32,
    lpg_env: f32,
    lpg_svf: CytomicSvf,
    has_triggered: bool,
    last_trig: f32,
    rng: u32,
    modal_y1: [f32; 4],
    modal_y2: [f32; 4],
}

impl Default for MacroOscillatorII {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroOscillatorII {
    pub fn new() -> Self {
        Self {
            model: 0,
            tune_st: 0.0,
            harmonics: 0.5,
            timbre: 0.5,
            morph: 0.5,
            lpg_decay: 0.45,
            phase: 0.0,
            mod_phase: 0.0,
            lpg_env: 0.85,
            lpg_svf: CytomicSvf::new(),
            has_triggered: false,
            last_trig: 0.0,
            rng: 0x9E37_79B9,
            modal_y1: [0.0; 4],
            modal_y2: [0.0; 4],
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        ((self.rng as i32 as f32) / 2_147_483_648.0).clamp(-1.0, 1.0)
    }
}

const MO2_INPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 1, name: "Trigger In", kind: PortKind::Gate },
    PortDesc { id: 2, name: "Level/Strike CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Timbre CV", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "Morph CV", kind: PortKind::ModCv },
];

const MO2_OUTPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "Main Out", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Aux Out", kind: PortKind::Audio },
];

impl Module for MacroOscillatorII {
    fn kind(&self) -> ModuleKind {
        ModuleKind::MacroOscillatorII
    }

    fn inputs(&self) -> &[PortDesc] {
        &MO2_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &MO2_OUTPUTS
    }

    fn param_count(&self) -> usize {
        6
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.model as f32,
            1 => self.tune_st,
            2 => self.harmonics,
            3 => self.timbre,
            4 => self.morph,
            5 => self.lpg_decay,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.model = value.clamp(0.0, 15.0) as u8,
            1 => self.tune_st = value.clamp(-48.0, 48.0),
            2 => self.harmonics = value.clamp(0.0, 1.0),
            3 => self.timbre = value.clamp(0.0, 1.0),
            4 => self.morph = value.clamp(0.0, 1.0),
            5 => self.lpg_decay = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.mod_phase = 0.0;
        self.lpg_env = 0.85;
        self.has_triggered = false;
        self.last_trig = 0.0;
        self.lpg_svf.clear();
        self.modal_y1 = [0.0; 4];
        self.modal_y2 = [0.0; 4];
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 2 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let trig_connected = inputs.len() > 1 && inputs[1].poly[0][..n].iter().any(|&v| v >= 2.5);
        if trig_connected {
            self.has_triggered = true;
        }

        for f in 0..n {
            let pitch_cv = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let trig = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let lvl_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.1 } else { 0.0 };
            let t_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 0.1 } else { 0.0 };
            let m_cv = if inputs.len() > 4 { inputs[4].get_cv(0, f) * 0.1 } else { 0.0 };

            let timb = (self.timbre + t_cv).clamp(0.0, 1.0);
            let morp = (self.morph + m_cv).clamp(0.0, 1.0);
            let harm = self.harmonics;

            let mut impulse = 0.0_f32;
            if trig >= 2.5 && self.last_trig < 2.5 {
                self.lpg_env = 1.0;
                impulse = 1.0;
                if self.model >= 8 {
                    self.phase = 0.0;
                }
            }
            self.last_trig = trig;

            if self.has_triggered {
                let tau_s = 0.035 + self.lpg_decay * 1.1;
                self.lpg_env *= exp(-1.0 / (tau_s * sr));
            } else {
                // Normalled open when trigger is unpatched
                self.lpg_env = 0.85;
            }
            let effective_level = (self.lpg_env + lvl_cv).clamp(0.0, 1.0);

            let base_freq = cv_to_freq(pitch_cv + self.tune_st / 12.0).clamp(18.0, sr * 0.44);
            let dt = base_freq / sr;

            let (raw_main, raw_aux) = if self.model < 8 {
                // 8 Pitched synthesis models
                self.phase = (self.phase + dt).rem_euclid(1.0);
                let ratio = 1.0 + (harm * 5.0).round() * 0.5;
                self.mod_phase = (self.mod_phase + dt * ratio).rem_euclid(1.0);

                match self.model {
                    0 => {
                        // VA Saw + Square morph
                        let saw = 2.0 * self.phase - 1.0;
                        let sq = if self.phase < 0.2 + morp * 0.6 { 1.0 } else { -1.0 };
                        (saw * (1.0 - timb) + sq * timb, sq * 0.7)
                    }
                    1 => {
                        // Wavefold
                        let s = sin(self.phase * TWO_PI);
                        (soft_clip(sin(s * (1.0 + timb * 7.0)) + morp * 0.3 * s), s * 0.7)
                    }
                    2 => {
                        // 2-Op FM
                        let m = sin(self.mod_phase * TWO_PI);
                        let c = sin(self.phase * TWO_PI + m * timb * 5.5);
                        (c, m * 0.7)
                    }
                    3 => {
                        // Swarm
                        let s1 = sin(self.phase * TWO_PI);
                        let s2 = sin((self.phase * 1.01 + morp * 0.25) * TWO_PI);
                        let s3 = sin((self.phase * 0.99 - timb * 0.25) * TWO_PI);
                        ((s1 + s2 + s3) * 0.38, s2 * 0.7)
                    }
                    4 => {
                        // Additive
                        let mut acc = 0.0_f32;
                        for k in 1..=6 {
                            let kf = k as f32;
                            acc += sin(self.phase * TWO_PI * kf) / powf(kf, 0.4 + harm * 1.6);
                        }
                        (soft_clip(acc * 0.6), sin(self.phase * TWO_PI) * 0.6)
                    }
                    5 => {
                        // Chord triad
                        let c = sin(self.phase * TWO_PI)
                            + sin(self.phase * 1.25 * TWO_PI) * 0.8
                            + sin(self.phase * 1.5 * TWO_PI) * 0.7;
                        (soft_clip(c * 0.42), sin(self.phase * 0.5 * TWO_PI) * 0.6)
                    }
                    6 => {
                        // Formant
                        let exc = 2.0 * self.phase - 1.0;
                        let fc = (300.0 + timb * 1800.0).clamp(120.0, sr * 0.4);
                        let f_sig = self.lpg_svf.process(exc, fc, 2.0 + morp * 6.0, SvfMode::Bp12, sr);
                        (soft_clip(f_sig * 1.5), exc * 0.5)
                    }
                    _ => {
                        // 7: Modal Bell
                        let ratios = [1.0, 2.756, 5.404, 8.933];
                        let mut sum = 0.0_f32;
                        for m_idx in 0..4 {
                            let mf = (base_freq * ratios[m_idx] * (1.0 + harm * 0.3)).clamp(20.0, sr * 0.43);
                            let w = TWO_PI * mf / sr;
                            let r = (0.9992 - (m_idx as f32) * 0.0005 * (1.0 - morp * 0.8)).clamp(0.9, 0.9997);
                            let y = 2.0 * r * cos(w) * self.modal_y1[m_idx]
                                - r * r * self.modal_y2[m_idx]
                                + (impulse + 0.002 * sin(self.phase * TWO_PI)) * (1.0 / (m_idx as f32 + 1.0));
                            self.modal_y2[m_idx] = self.modal_y1[m_idx];
                            self.modal_y1[m_idx] = y;
                            sum += y;
                        }
                        (soft_clip(sum * 0.5), soft_clip(self.modal_y1[0]))
                    }
                }
            } else {
                // 8 Percussion / Noise models (also auto-pulse gently if never triggered so preview stays audible)
                if !self.has_triggered {
                    let old_p = self.mod_phase;
                    self.mod_phase = (self.mod_phase + 2.0 / sr).rem_euclid(1.0); // 2 Hz internal preview pulse
                    if self.mod_phase < old_p {
                        self.lpg_env = 1.0;
                        impulse = 1.0;
                    }
                    self.lpg_env *= exp(-1.0 / ((0.06 + self.lpg_decay * 0.5) * sr));
                }

                let nz = self.next_noise();
                match self.model {
                    8 => {
                        // Analog Kick (pitch-swept sine + click)
                        let f_sweep = base_freq * (0.25 + 2.5 * self.lpg_env * self.lpg_env);
                        self.phase = (self.phase + (f_sweep / sr)).rem_euclid(1.0);
                        let body = sin(self.phase * TWO_PI) * (0.6 + 0.8 * self.lpg_env);
                        let click = nz * impulse * 0.6;
                        (soft_clip(body + click), soft_clip(body))
                    }
                    9 => {
                        // Analog Snare (dual resonant body + crisp snare wire noise)
                        self.phase = (self.phase + dt).rem_euclid(1.0);
                        let body = sin(self.phase * TWO_PI) + 0.6 * sin(self.phase * 1.53 * TWO_PI);
                        let snap = self.lpg_svf.process(nz, 1800.0 + timb * 4000.0, 1.5, SvfMode::Hp12, sr);
                        let mix = body * self.lpg_env * 0.5 + snap * (0.4 + morp * 0.6) * self.lpg_env;
                        (soft_clip(mix), snap * self.lpg_env)
                    }
                    10 => {
                        // Metallic Hi-Hat (6-oscillator inharmonic cluster + HPF)
                        self.phase = (self.phase + dt * 3.17).rem_euclid(1.0);
                        let cluster = sin(self.phase * TWO_PI)
                            * sin(self.phase * 1.43 * TWO_PI)
                            * sin(self.phase * 2.11 * TWO_PI)
                            + nz * 0.4;
                        let hp = self.lpg_svf.process(cluster, 4500.0 + timb * 4500.0, 1.2 + harm * 3.0, SvfMode::Hp12, sr);
                        (soft_clip(hp * self.lpg_env * 1.6), nz * self.lpg_env)
                    }
                    _ => {
                        // Modal / FM Percussion & Noise bursts
                        self.phase = (self.phase + dt * (1.0 + harm * 2.0)).rem_euclid(1.0);
                        let fm = sin(self.phase * TWO_PI + nz * timb * 3.0 * self.lpg_env);
                        (soft_clip(fm * self.lpg_env + nz * impulse * 0.3), nz * self.lpg_env)
                    }
                }
            };

            // Internal Strike LPG filter + VCA
            let fc_lpg = (40.0 + effective_level * effective_level * 16_000.0).clamp(30.0, sr * 0.43);
            let out_main = if self.model < 8 {
                let filt = self.lpg_svf.process(raw_main, fc_lpg, 0.75 + timb * 0.6, SvfMode::Lp12, sr);
                soft_clip(filt * effective_level)
            } else {
                soft_clip(raw_main)
            };
            let out_aux = soft_clip(raw_aux * effective_level);

            outputs[0].set_audio_mono(f, out_main);
            outputs[0].set_cv(0, f, out_main * 5.0);
            outputs[1].set_audio_mono(f, out_aux);
            outputs[1].set_cv(0, f, out_aux * 5.0);
        }
    }
}

// ============================================================================
// 29. SympatheticModalResonator — 4-Voice Poly 64-Mode SimdModalBank64
// ============================================================================

pub struct SympatheticModalResonator {
    freq_hz: f32,
    structure: f32,  // 0..1 (inharmonicity: string -> bar -> plate -> bell)
    brightness: f32, // 0..1
    damping: f32,    // 0..1
    position: f32,   // 0..1 (strike position spatial comb)
    polyphony: u8,   // 1..=4
    banks: Box<[SimdModalBank64; 4]>,
    voice_freq: [f32; 4],
    next_voice: usize,
    last_strum: f32,
    strum_env: [f32; 4],
    rng: u32,
}

impl Default for SympatheticModalResonator {
    fn default() -> Self {
        Self::new()
    }
}

impl SympatheticModalResonator {
    pub fn new() -> Self {
        let mut s = Self {
            freq_hz: 220.0,
            structure: 0.35,
            brightness: 0.6,
            damping: 0.65,
            position: 0.3,
            polyphony: 4,
            banks: Box::new([SimdModalBank64::new(); 4]),
            voice_freq: [220.0; 4],
            next_voice: 0,
            last_strum: 0.0,
            strum_env: [0.0; 4],
            rng: 0x5429_1107,
        };
        for v in 0..4 {
            s.retune_voice(v, 220.0);
        }
        s
    }

    fn retune_voice(&mut self, voice: usize, f0: f32) {
        let sr = RATE as f32;
        self.voice_freq[voice] = f0;
        let base_decay = 0.08 + self.damping * 3.2;
        let bank = &mut self.banks[voice];

        // 48 primary body modes (0..48) + 16 sympathetic string modes (48..64)
        for k in 0..48 {
            let kf = (k + 1) as f32;
            // Structure morphs harmonic -> stiff bar -> plate inharmonicity
            let stiff = self.structure * self.structure * 0.025;
            let ratio = kf * (1.0 + stiff * kf * kf).sqrt();
            let mode_f = f0 * ratio;
            let hf_rolloff = powf(kf, 1.2 - self.brightness * 0.85);
            let pos_amp = abs(sin(PI * kf * self.position.clamp(0.05, 0.95))).max(0.15);
            let decay = base_decay / (1.0 + 0.12 * kf * (1.1 - self.brightness * 0.7));
            let gain = (TWO_PI / sr) * 2.8 * pos_amp / hf_rolloff.max(1.0);
            bank.set_mode(k, mode_f, decay, gain, sr);
        }

        // 16 sympathetic resonance modes tuned to fifths/octaves/thirds around f0
        const SYMP_RATIOS: [f32; 8] = [0.5, 1.0, 1.498, 2.0, 2.996, 4.0, 1.25, 2.5];
        for s_idx in 0..16 {
            let r = SYMP_RATIOS[s_idx % 8] * if s_idx >= 8 { 2.0 } else { 1.0 };
            let mode_f = f0 * r;
            let decay = base_decay * 1.35;
            let gain = (TWO_PI / sr) * 0.9 / (1.0 + 0.1 * s_idx as f32);
            bank.set_mode(48 + s_idx, mode_f, decay, gain, sr);
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        ((self.rng as i32 as f32) / 2_147_483_648.0).clamp(-1.0, 1.0)
    }
}

const SMR_INPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Audio Exciter In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 2, name: "Strum Trigger", kind: PortKind::Gate },
    PortDesc { id: 3, name: "Structure CV", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "Brightness CV", kind: PortKind::ModCv },
];

const SMR_OUTPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "Odd Out (L)", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Even Out (R)", kind: PortKind::Audio },
];

impl Module for SympatheticModalResonator {
    fn kind(&self) -> ModuleKind {
        ModuleKind::SympatheticModalResonator
    }

    fn inputs(&self) -> &[PortDesc] {
        &SMR_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &SMR_OUTPUTS
    }

    fn param_count(&self) -> usize {
        6
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.freq_hz,
            1 => self.structure,
            2 => self.brightness,
            3 => self.damping,
            4 => self.position,
            5 => self.polyphony as f32,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.freq_hz = value.clamp(40.0, 2000.0),
            1 => self.structure = value.clamp(0.0, 1.0),
            2 => self.brightness = value.clamp(0.0, 1.0),
            3 => self.damping = value.clamp(0.0, 1.0),
            4 => self.position = value.clamp(0.05, 0.95),
            5 => self.polyphony = value.clamp(1.0, 4.0) as u8,
            _ => {}
        }
        let f0 = self.freq_hz;
        for v in 0..4 {
            self.retune_voice(v, f0);
        }
    }

    fn reset(&mut self) {
        for v in 0..4 {
            self.banks[v].clear();
            self.strum_env[v] = 0.0;
        }
        self.last_strum = 0.0;
        self.next_voice = 0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 2 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let max_v = (self.polyphony as usize).clamp(1, 4);

        for f in 0..n {
            let ext = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let pitch_cv = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let strum = if inputs.len() > 2 { inputs[2].get_cv(0, f) } else { 0.0 };
            let str_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 0.05 } else { 0.0 };
            let bri_cv = if inputs.len() > 4 { inputs[4].get_cv(0, f) * 0.05 } else { 0.0 };

            let target_f0 = (self.freq_hz * (cv_to_freq(pitch_cv) / 261.6256)).clamp(35.0, 2200.0);

            if strum >= 2.5 && self.last_strum < 2.5 {
                let v = self.next_voice % max_v;
                self.next_voice = (self.next_voice + 1) % max_v;
                // Temporarily reflect CV modulation on retune
                let saved_s = self.structure;
                let saved_b = self.brightness;
                self.structure = (saved_s + str_cv).clamp(0.0, 1.0);
                self.brightness = (saved_b + bri_cv).clamp(0.0, 1.0);
                self.retune_voice(v, target_f0);
                self.structure = saved_s;
                self.brightness = saved_b;
                self.strum_env[v] = 1.0;
            }
            self.last_strum = strum;

            // Update active voice 0 continuously when Strum Trigger (port 2) is unconnected
            let strum_unconnected = inputs.get(2).map_or(true, |b| !b.connected);
            if (target_f0 - self.voice_freq[0]).abs() > 0.25 && strum_unconnected {
                let saved_s = self.structure;
                let saved_b = self.brightness;
                self.structure = (saved_s + str_cv).clamp(0.0, 1.0);
                self.brightness = (saved_b + bri_cv).clamp(0.0, 1.0);
                self.retune_voice(0, target_f0);
                self.structure = saved_s;
                self.brightness = saved_b;
            }

            let ext_mono = 0.5 * (ext[0] + ext[1]);
            let nz = self.next_noise();
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in 0..max_v {
                let mallet = nz * self.strum_env[v] * 0.55;
                self.strum_env[v] *= exp(-1.0 / (0.003 * sr));
                let exc = ext_mono * (if v == 0 { 0.65 } else { 0.15 }) + mallet;
                let (main_modes, symp_modes) = self.banks[v].process_split_ab(exc, exc * 0.45);
                let l = main_modes * 0.8 + symp_modes * 0.5;
                let r = main_modes * 0.5 + symp_modes * 0.85;
                if v % 2 == 0 {
                    sum_l += l;
                    sum_r += r;
                } else {
                    sum_l += r;
                    sum_r += l;
                }
            }

            let out_l = soft_clip(sum_l);
            let out_r = soft_clip(sum_r);
            outputs[0].set_audio(f, [out_l, out_r]);
            outputs[0].set_cv(0, f, out_l * 5.0);
            outputs[1].set_audio(f, [out_r, out_l]);
            outputs[1].set_cv(0, f, out_r * 5.0);
        }
    }
}

// ============================================================================
// 30. PhysicalVoiceExciter — Bow/Blow/Strike + Dispersive Waveguide + Body
// ============================================================================

const WG_LEN: usize = 4096;

pub struct PhysicalVoiceExciter {
    exciter_morph: f32, // 0=Bow, 0.5=Blow, 1.0=Strike
    tune_st: f32,
    pressure: f32,
    dispersion: f32,
    damping: f32,
    space: f32,
    delay: Vec<f32>,
    write_pos: usize,
    lp_state: f32,
    ap_x1: f32,
    ap_y1: f32,
    dc_x1: f32,
    dc_y1: f32,
    body_svf: CytomicSvf,
    strike_env: f32,
    last_gate: f32,
    rng: u32,
}

impl Default for PhysicalVoiceExciter {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalVoiceExciter {
    pub fn new() -> Self {
        Self {
            exciter_morph: 0.5,
            tune_st: 0.0,
            pressure: 0.55,
            dispersion: 0.4,
            damping: 0.5,
            space: 0.25,
            delay: vec![0.0; WG_LEN],
            write_pos: 0,
            lp_state: 0.0,
            ap_x1: 0.0,
            ap_y1: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            body_svf: CytomicSvf::new(),
            strike_env: 0.0,
            last_gate: 0.0,
            rng: 0x7711_3399,
        }
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        ((self.rng as i32 as f32) / 2_147_483_648.0).clamp(-1.0, 1.0)
    }

    #[inline]
    fn read_frac(&self, delay_samples: f32) -> f32 {
        let mask = WG_LEN - 1;
        let d = delay_samples.clamp(2.0, (WG_LEN - 4) as f32);
        let pos = (self.write_pos as f32) - d;
        let i0 = (pos.floor() as isize).rem_euclid(WG_LEN as isize) as usize;
        let i1 = (i0 + 1) & mask;
        let frac = pos - pos.floor();
        self.delay[i0] + (self.delay[i1] - self.delay[i0]) * frac
    }
}

const PVE_INPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Audio Exciter In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 2, name: "Gate/Blow CV", kind: PortKind::Gate },
    PortDesc { id: 3, name: "Morph CV", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "Damping CV", kind: PortKind::ModCv },
];

const PVE_OUTPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "Main Out", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Body Aux Out", kind: PortKind::Audio },
];

impl Module for PhysicalVoiceExciter {
    fn kind(&self) -> ModuleKind {
        ModuleKind::PhysicalVoiceExciter
    }

    fn inputs(&self) -> &[PortDesc] {
        &PVE_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &PVE_OUTPUTS
    }

    fn param_count(&self) -> usize {
        6
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.exciter_morph,
            1 => self.tune_st,
            2 => self.pressure,
            3 => self.dispersion,
            4 => self.damping,
            5 => self.space,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.exciter_morph = value.clamp(0.0, 1.0),
            1 => self.tune_st = value.clamp(-24.0, 24.0),
            2 => self.pressure = value.clamp(0.0, 1.0),
            3 => self.dispersion = value.clamp(0.0, 1.0),
            4 => self.damping = value.clamp(0.0, 1.0),
            5 => self.space = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.delay.fill(0.0);
        self.write_pos = 0;
        self.lp_state = 0.0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.body_svf.clear();
        self.strike_env = 0.0;
        self.last_gate = 0.0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 2 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let gate_connected = inputs.len() > 2 && inputs[2].poly[0][..n].iter().any(|&v| abs(v) > 1e-4);

        for f in 0..n {
            let ext = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let pitch_cv = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let gate_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) } else { 0.0 };
            let morph_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 0.1 } else { 0.0 };
            let damp_cv = if inputs.len() > 4 { inputs[4].get_cv(0, f) * 0.1 } else { 0.0 };

            if gate_cv >= 2.5 && self.last_gate < 2.5 {
                self.strike_env = 1.0;
            }
            self.last_gate = gate_cv;
            self.strike_env *= exp(-1.0 / (0.004 * sr));

            let active_drive = if gate_connected {
                (gate_cv * 0.1).clamp(0.0, 1.0)
            } else {
                1.0
            };

            let morph = (self.exciter_morph + morph_cv).clamp(0.0, 1.0);
            let damp = (self.damping + damp_cv).clamp(0.05, 0.98);
            let freq = cv_to_freq(pitch_cv + self.tune_st / 12.0).clamp(35.0, 1800.0);
            let delay_len = (sr / freq - 1.5).clamp(8.0, (WG_LEN - 8) as f32);

            let wg_out = self.read_frac(delay_len);
            let nz = self.next_noise();

            // 1. Bow friction nonlinearity (stick-slip)
            let bow_vel = self.pressure * 0.55 * active_drive;
            let dv = bow_vel - wg_out;
            let bow_mu = 1.0 / (1.0 + 3.2 * dv * dv);
            let bow_exc = dv * bow_mu * (0.45 + 0.1 * nz);

            // 2. Blow air-jet / reed cubic reflection
            let jet_p = self.pressure * 0.7 * active_drive + nz * 0.06 * active_drive;
            let reed_diff = jet_p - wg_out * 0.6;
            let blow_exc = soft_clip(reed_diff - 0.35 * reed_diff * reed_diff * reed_diff) * 0.65;

            // 3. Strike mallet pulse
            let strike_exc = nz * self.strike_env * (0.4 + 0.6 * self.pressure);

            let exciter = if morph < 0.5 {
                let t = morph * 2.0;
                bow_exc * (1.0 - t) + blow_exc * t
            } else {
                let t = (morph - 0.5) * 2.0;
                blow_exc * (1.0 - t) + strike_exc * t
            };

            let ext_in = 0.5 * (ext[0] + ext[1]);
            let loop_in = wg_out + exciter + ext_in * 0.4;

            // Loop lowpass damping
            let lp_c = (0.15 + (1.0 - damp) * 0.78).clamp(0.08, 0.94);
            self.lp_state += (loop_in - self.lp_state) * lp_c;

            // Allpass dispersion (stiff string / waveguide dispersion)
            let ap_a = (self.dispersion * 0.65).clamp(0.0, 0.75);
            let ap_out = ap_a * (self.lp_state - self.ap_y1) + self.ap_x1;
            self.ap_x1 = self.lp_state;
            self.ap_y1 = ap_out;

            // DC blocker inside waveguide loop
            let dc_y = ap_out - self.dc_x1 + 0.995 * self.dc_y1;
            self.dc_x1 = ap_out;
            self.dc_y1 = dc_y;

            let mut fb = soft_clip(dc_y * (0.996 - 0.02 * damp));
            if abs(fb) < 1e-24 || !fb.is_finite() {
                fb = 0.0;
            }
            self.delay[self.write_pos] = fb;
            self.write_pos = (self.write_pos + 1) & (WG_LEN - 1);

            let body = self.body_svf.process(wg_out, (freq * 1.8).clamp(120.0, 4500.0), 1.8 + self.space * 3.0, SvfMode::Bp12, sr);
            let main_out = soft_clip(wg_out * (1.0 - self.space * 0.4) + body * self.space * 0.9);
            let aux_out = soft_clip(body);

            outputs[0].set_audio_mono(f, main_out);
            outputs[0].set_cv(0, f, main_out * 5.0);
            outputs[1].set_audio_mono(f, aux_out);
            outputs[1].set_cv(0, f, aux_out * 5.0);
        }
    }
}

// ============================================================================
// 31. TextureGranularI — 4s Stereo Circular Buffer, 32 Hann Grains, Freeze
// ============================================================================

const TG1_BUF_LEN: usize = 192_000; // 4.0 seconds @ 48 kHz
const TG1_GRAINS: usize = 32;

#[derive(Clone, Copy)]
struct TexGrain {
    active: bool,
    pos: f32,
    phase: f32,
    phase_inc: f32,
    speed: f32,
    pan_l: f32,
    pan_r: f32,
}

impl TexGrain {
    const fn empty() -> Self {
        Self {
            active: false,
            pos: 0.0,
            phase: 0.0,
            phase_inc: 0.001,
            speed: 1.0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }
}

pub struct TextureGranularI {
    position: f32,  // 0..1
    size: f32,      // 0.05..1.0
    pitch_st: f32,  // -24..+24
    density: f32,   // 0..1
    texture: f32,   // 0..1
    freeze: bool,
    feedback: f32,  // 0..0.95
    reverb: f32,    // 0..1
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_pos: usize,
    grains: [TexGrain; TG1_GRAINS],
    spawn_accum: f32,
    last_trig: f32,
    rev_buf_l: Vec<f32>,
    rev_buf_r: Vec<f32>,
    rev_pos: usize,
    rng: u32,
}

impl Default for TextureGranularI {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureGranularI {
    pub fn new() -> Self {
        Self {
            position: 0.25,
            size: 0.45,
            pitch_st: 0.0,
            density: 0.55,
            texture: 0.5,
            freeze: false,
            feedback: 0.25,
            reverb: 0.35,
            buf_l: vec![0.0; TG1_BUF_LEN],
            buf_r: vec![0.0; TG1_BUF_LEN],
            write_pos: 0,
            grains: [TexGrain::empty(); TG1_GRAINS],
            spawn_accum: 0.0,
            last_trig: 0.0,
            rev_buf_l: vec![0.0; 4096],
            rev_buf_r: vec![0.0; 4096],
            rev_pos: 0,
            rng: 0xC10D_5123,
        }
    }

    #[inline]
    fn next_uni(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng as f32) / (u32::MAX as f32)
    }

    #[inline]
    fn read_buf(buf: &[f32], pos: f32) -> f32 {
        let len = buf.len();
        let p = pos.rem_euclid(len as f32);
        let i0 = (p as usize).min(len - 1);
        let i1 = if i0 + 1 >= len { 0 } else { i0 + 1 };
        let frac = p - (i0 as f32);
        buf[i0] + (buf[i1] - buf[i0]) * frac
    }

    fn spawn_grain(&mut self, pos: f32, size: f32, pitch_st: f32, texture: f32) {
        let sr = RATE as f32;
        let len_samples = (0.015 + size * 0.45) * sr;
        let speed = exp2((pitch_st / 12.0).clamp(-3.0, 3.0));
        let jitter = (self.next_uni() - 0.5) * texture * 4096.0;
        let start = ((self.write_pos as f32) - pos * (TG1_BUF_LEN as f32 * 0.85) + jitter)
            .rem_euclid(TG1_BUF_LEN as f32);
        let pan = (0.5 + (self.next_uni() - 0.5) * texture).clamp(0.0, 1.0);
        let pan_l = cos(pan * PI * 0.5);
        let pan_r = sin(pan * PI * 0.5);

        for g in &mut self.grains {
            if !g.active {
                g.active = true;
                g.pos = start;
                g.phase = 0.0;
                g.phase_inc = 1.0 / len_samples.max(64.0);
                g.speed = speed;
                g.pan_l = pan_l;
                g.pan_r = pan_r;
                return;
            }
        }
        // Recycle slot 0 if all 32 active
        self.grains[0] = TexGrain {
            active: true,
            pos: start,
            phase: 0.0,
            phase_inc: 1.0 / len_samples.max(64.0),
            speed,
            pan_l,
            pan_r,
        };
    }
}

const TG1_INPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "Audio In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Trigger In", kind: PortKind::Gate },
    PortDesc { id: 2, name: "Position CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Pitch CV", kind: PortKind::PitchCv },
    PortDesc { id: 4, name: "Size CV", kind: PortKind::ModCv },
    PortDesc { id: 5, name: "Density CV", kind: PortKind::ModCv },
];

const TG1_OUTPUTS: [PortDesc; 1] = [
    PortDesc { id: 0, name: "Stereo Out", kind: PortKind::Audio },
];

impl Module for TextureGranularI {
    fn kind(&self) -> ModuleKind {
        ModuleKind::TextureGranularI
    }

    fn inputs(&self) -> &[PortDesc] {
        &TG1_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &TG1_OUTPUTS
    }

    fn param_count(&self) -> usize {
        8
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.position,
            1 => self.size,
            2 => self.pitch_st,
            3 => self.density,
            4 => self.texture,
            5 => if self.freeze { 1.0 } else { 0.0 },
            6 => self.feedback,
            7 => self.reverb,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.position = value.clamp(0.0, 1.0),
            1 => self.size = value.clamp(0.05, 1.0),
            2 => self.pitch_st = value.clamp(-24.0, 24.0),
            3 => self.density = value.clamp(0.0, 1.0),
            4 => self.texture = value.clamp(0.0, 1.0),
            5 => self.freeze = value >= 0.5,
            6 => self.feedback = value.clamp(0.0, 0.95),
            7 => self.reverb = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.rev_buf_l.fill(0.0);
        self.rev_buf_r.fill(0.0);
        self.grains = [TexGrain::empty(); TG1_GRAINS];
        self.write_pos = 0;
        self.rev_pos = 0;
        self.spawn_accum = 0.0;
        self.last_trig = 0.0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.is_empty() {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let mut fb_prev = [0.0_f32; 2];

        for f in 0..n {
            let in_audio = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let trig = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let pos_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.1 } else { 0.0 };
            let pitch_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 12.0 } else { 0.0 };
            let size_cv = if inputs.len() > 4 { inputs[4].get_cv(0, f) * 0.05 } else { 0.0 };
            let dens_cv = if inputs.len() > 5 { inputs[5].get_cv(0, f) * 0.05 } else { 0.0 };

            let eff_pos = (self.position + pos_cv).clamp(0.0, 1.0);
            let eff_size = (self.size + size_cv).clamp(0.05, 1.0);
            let eff_pitch = (self.pitch_st + pitch_cv).clamp(-24.0, 24.0);
            let eff_dens = (self.density + dens_cv).clamp(0.02, 1.0);

            if !self.freeze {
                self.buf_l[self.write_pos] = soft_clip(in_audio[0] + fb_prev[0] * self.feedback);
                self.buf_r[self.write_pos] = soft_clip(in_audio[1] + fb_prev[1] * self.feedback);
                self.write_pos += 1;
                if self.write_pos >= TG1_BUF_LEN {
                    self.write_pos = 0;
                }
            }

            let trig_rose = trig >= 2.5 && self.last_trig < 2.5;
            self.last_trig = trig;

            let spawn_rate_hz = 2.0 + eff_dens * 42.0;
            self.spawn_accum += spawn_rate_hz / sr;
            if trig_rose || self.spawn_accum >= 1.0 {
                if self.spawn_accum >= 1.0 {
                    self.spawn_accum -= 1.0;
                }
                self.spawn_grain(eff_pos, eff_size, eff_pitch, self.texture);
            }

            let mut gran_l = 0.0_f32;
            let mut gran_r = 0.0_f32;
            for g in &mut self.grains {
                if !g.active {
                    continue;
                }
                let win = 0.5 * (1.0 - cos(TWO_PI * g.phase));
                let sl = Self::read_buf(&self.buf_l, g.pos);
                let sr_s = Self::read_buf(&self.buf_r, g.pos);
                gran_l += sl * win * g.pan_l * 0.35;
                gran_r += sr_s * win * g.pan_r * 0.35;
                g.pos = (g.pos + g.speed).rem_euclid(TG1_BUF_LEN as f32);
                g.phase += g.phase_inc;
                if g.phase >= 1.0 {
                    g.active = false;
                }
            }

            fb_prev = [gran_l, gran_r];

            // Diffused stereo reverb tail
            let rp_a = (self.rev_pos + 4096 - 1423) & 4095;
            let rp_b = (self.rev_pos + 4096 - 2137) & 4095;
            let rev_l = self.rev_buf_l[rp_a];
            let rev_r = self.rev_buf_r[rp_b];
            self.rev_buf_l[self.rev_pos] = soft_clip(gran_l + rev_r * 0.62);
            self.rev_buf_r[self.rev_pos] = soft_clip(gran_r + rev_l * 0.62);
            self.rev_pos = (self.rev_pos + 1) & 4095;

            let mix_l = soft_clip(in_audio[0] * 0.35 + gran_l * 0.75 + rev_l * self.reverb * 0.55);
            let mix_r = soft_clip(in_audio[1] * 0.35 + gran_r * 0.75 + rev_r * self.reverb * 0.55);

            outputs[0].set_audio(f, [mix_l, mix_r]);
            outputs[0].set_cv(0, f, mix_l * 5.0);
        }
    }
}

// ============================================================================
// 32. TextureGranularII — Dual-Tap Granular Delay/Freezer (LoFi/Tape/Crisp)
// ============================================================================

const TG2_BUF_LEN: usize = 96_000; // 2.0 seconds @ 48 kHz

pub struct TextureGranularII {
    time: f32,     // 0.05..1.0
    density: f32,  // 0..1
    pitch_st: f32, // -24..+24
    quality: u8,   // 0=LoFi, 1=Tape, 2=Crisp
    feedback: f32, // 0..0.9
    dry_wet: f32,  // 0..1
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_pos: usize,
    tap_phase_a: f32,
    tap_phase_b: f32,
    tap_pos_a: f32,
    tap_pos_b: f32,
    wow_phase: f32,
    tape_lp_l: f32,
    tape_lp_r: f32,
    lofi_hold_l: f32,
    lofi_hold_r: f32,
    lofi_cnt: u8,
    last_seed: f32,
}

impl Default for TextureGranularII {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureGranularII {
    pub fn new() -> Self {
        Self {
            time: 0.4,
            density: 0.5,
            pitch_st: 0.0,
            quality: 2,
            feedback: 0.3,
            dry_wet: 0.5,
            buf_l: vec![0.0; TG2_BUF_LEN],
            buf_r: vec![0.0; TG2_BUF_LEN],
            write_pos: 0,
            tap_phase_a: 0.0,
            tap_phase_b: 0.5,
            tap_pos_a: 0.0,
            tap_pos_b: 0.0,
            wow_phase: 0.0,
            tape_lp_l: 0.0,
            tape_lp_r: 0.0,
            lofi_hold_l: 0.0,
            lofi_hold_r: 0.0,
            lofi_cnt: 0,
            last_seed: 0.0,
        }
    }

    #[inline]
    fn read_buf(buf: &[f32], pos: f32) -> f32 {
        let len = buf.len();
        let p = pos.rem_euclid(len as f32);
        let i0 = (p as usize).min(len - 1);
        let i1 = if i0 + 1 >= len { 0 } else { i0 + 1 };
        let frac = p - (i0 as f32);
        buf[i0] + (buf[i1] - buf[i0]) * frac
    }
}

const TG2_INPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Audio In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Seed Trigger", kind: PortKind::Gate },
    PortDesc { id: 2, name: "Time CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Pitch CV", kind: PortKind::PitchCv },
    PortDesc { id: 4, name: "Density CV", kind: PortKind::ModCv },
];

const TG2_OUTPUTS: [PortDesc; 1] = [
    PortDesc { id: 0, name: "Stereo Out", kind: PortKind::Audio },
];

impl Module for TextureGranularII {
    fn kind(&self) -> ModuleKind {
        ModuleKind::TextureGranularII
    }

    fn inputs(&self) -> &[PortDesc] {
        &TG2_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &TG2_OUTPUTS
    }

    fn param_count(&self) -> usize {
        6
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.time,
            1 => self.density,
            2 => self.pitch_st,
            3 => self.quality as f32,
            4 => self.feedback,
            5 => self.dry_wet,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.time = value.clamp(0.05, 1.0),
            1 => self.density = value.clamp(0.0, 1.0),
            2 => self.pitch_st = value.clamp(-24.0, 24.0),
            3 => self.quality = value.clamp(0.0, 2.0) as u8,
            4 => self.feedback = value.clamp(0.0, 0.9),
            5 => self.dry_wet = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_pos = 0;
        self.tap_phase_a = 0.0;
        self.tap_phase_b = 0.5;
        self.tap_pos_a = 0.0;
        self.tap_pos_b = 0.0;
        self.tape_lp_l = 0.0;
        self.tape_lp_r = 0.0;
        self.lofi_hold_l = 0.0;
        self.lofi_hold_r = 0.0;
        self.lofi_cnt = 0;
        self.last_seed = 0.0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.is_empty() {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let mut fb_prev = [0.0_f32; 2];

        for f in 0..n {
            let in_audio = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let seed = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let time_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.05 } else { 0.0 };
            let pitch_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 12.0 } else { 0.0 };
            let dens_cv = if inputs.len() > 4 { inputs[4].get_cv(0, f) * 0.05 } else { 0.0 };

            let eff_time = (self.time + time_cv).clamp(0.04, 1.0);
            let eff_dens = (self.density + dens_cv).clamp(0.05, 1.0);
            let eff_pitch = (self.pitch_st + pitch_cv).clamp(-24.0, 24.0);
            let speed = exp2((eff_pitch / 12.0).clamp(-2.5, 2.5));

            self.wow_phase = (self.wow_phase + 0.65 / sr).rem_euclid(1.0);
            let wow = if self.quality == 1 {
                sin(self.wow_phase * TWO_PI) * 18.0
            } else {
                0.0
            };

            self.buf_l[self.write_pos] = soft_clip(in_audio[0] + fb_prev[0] * self.feedback);
            self.buf_r[self.write_pos] = soft_clip(in_audio[1] + fb_prev[1] * self.feedback);
            self.write_pos += 1;
            if self.write_pos >= TG2_BUF_LEN {
                self.write_pos = 0;
            }

            let delay_samples = eff_time * (TG2_BUF_LEN as f32 * 0.45) + wow;
            let grain_inc = (1.5 + eff_dens * 18.0) / sr;

            let seed_rose = seed >= 2.5 && self.last_seed < 2.5;
            self.last_seed = seed;
            if seed_rose {
                self.tap_phase_a = 0.0;
                self.tap_phase_b = 0.5;
                self.tap_pos_a = ((self.write_pos as f32) - delay_samples).rem_euclid(TG2_BUF_LEN as f32);
                self.tap_pos_b = ((self.write_pos as f32) - delay_samples * 0.65).rem_euclid(TG2_BUF_LEN as f32);
            }

            self.tap_phase_a += grain_inc;
            if self.tap_phase_a >= 1.0 {
                self.tap_phase_a -= 1.0;
                self.tap_pos_a = ((self.write_pos as f32) - delay_samples).rem_euclid(TG2_BUF_LEN as f32);
            }
            self.tap_phase_b += grain_inc;
            if self.tap_phase_b >= 1.0 {
                self.tap_phase_b -= 1.0;
                self.tap_pos_b = ((self.write_pos as f32) - delay_samples * 0.72).rem_euclid(TG2_BUF_LEN as f32);
            }

            let win_a = 0.5 * (1.0 - cos(TWO_PI * self.tap_phase_a));
            let win_b = 0.5 * (1.0 - cos(TWO_PI * self.tap_phase_b));

            let al = Self::read_buf(&self.buf_l, self.tap_pos_a);
            let ar = Self::read_buf(&self.buf_r, self.tap_pos_a);
            let bl = Self::read_buf(&self.buf_l, self.tap_pos_b);
            let br = Self::read_buf(&self.buf_r, self.tap_pos_b);

            self.tap_pos_a = (self.tap_pos_a + speed).rem_euclid(TG2_BUF_LEN as f32);
            self.tap_pos_b = (self.tap_pos_b + speed).rem_euclid(TG2_BUF_LEN as f32);

            let mut wet_l = al * win_a + bl * win_b;
            let mut wet_r = ar * win_a + br * win_b;

            match self.quality {
                0 => {
                    // LoFi: sample-rate decimation + 8-bit quantization
                    self.lofi_cnt = (self.lofi_cnt + 1) & 3;
                    if self.lofi_cnt == 0 {
                        self.lofi_hold_l = (wet_l * 127.0).round() / 127.0;
                        self.lofi_hold_r = (wet_r * 127.0).round() / 127.0;
                    }
                    wet_l = self.lofi_hold_l;
                    wet_r = self.lofi_hold_r;
                }
                1 => {
                    // Tape: warm HF rolloff + soft saturation
                    self.tape_lp_l += (wet_l - self.tape_lp_l) * 0.35;
                    self.tape_lp_r += (wet_r - self.tape_lp_r) * 0.35;
                    wet_l = soft_clip(self.tape_lp_l * 1.15);
                    wet_r = soft_clip(self.tape_lp_r * 1.15);
                }
                _ => {}
            }

            fb_prev = [wet_l, wet_r];
            let out_l = soft_clip(in_audio[0] * (1.0 - self.dry_wet) + wet_l * self.dry_wet);
            let out_r = soft_clip(in_audio[1] * (1.0 - self.dry_wet) + wet_r * self.dry_wet);

            outputs[0].set_audio(f, [out_l, out_r]);
            outputs[0].set_cv(0, f, out_l * 5.0);
        }
    }
}
