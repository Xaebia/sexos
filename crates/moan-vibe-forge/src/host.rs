// SPDX-License-Identifier: GPL-3.0-only
//! `prowave_engine::BlockInstrument` and `prowave_engine::BlockEffect` host
//! implementations backed by the `#![no_std]` [`VibeForgeVm`].

use crate::engine_traits::{BlockEffect, BlockInstrument, PITCH_BEND_CONTROL};

use crate::opcodes::{validate_program, ForgePreset, ForgeProgram, ValidationError, NUM_PARAMS};
use crate::vm::VibeForgeVm;

/// Maximum simultaneous polyphonic voices per [`VibeForgeInstrument`].
pub const MAX_VOICES: usize = 16;
const SCRATCH_BLOCK: usize = 128;

#[derive(Clone, Debug)]
struct ForgeVoice {
    vm: VibeForgeVm,
    note: u8,
    active: bool,
    gate: bool,
    sustained: bool,
    age: u64,
    quiet_frames: u32,
}

impl ForgeVoice {
    fn new(sample_rate: f32, delay_mask: u8) -> Self {
        Self {
            vm: VibeForgeVm::new_with_delay_mask(sample_rate, delay_mask),
            note: 60,
            active: false,
            gate: false,
            sustained: false,
            age: 0,
            quiet_frames: 0,
        }
    }
}

/// 16-voice polyphonic Vibe Forge instrument implementing `prowave_engine::BlockInstrument`.
#[derive(Clone, Debug)]
pub struct VibeForgeInstrument {
    program: ForgeProgram,
    presets: Vec<ForgePreset>,
    voices: Box<[ForgeVoice]>,
    params_norm: [f32; NUM_PARAMS],
    next_age: u64,
    sustain_pedal: bool,
    pitch_bend_semitones: f32,
    pitch_bend_range: f32,
    cc_volume: f32,
    cc_expression: f32,
}

impl VibeForgeInstrument {
    /// Creates a new 16-voice polyphonic instrument from a validated [`ForgeProgram`].
    pub fn new(program: ForgeProgram, sample_rate: f32) -> Result<Self, ValidationError> {
        validate_program(&program)?;
        let delay_mask = program.delay_usage_mask();
        let mut voices_vec = Vec::with_capacity(MAX_VOICES);
        let mut initial_norm = [0.0_f32; NUM_PARAMS];

        for (i, spec) in program.param_meta.iter().enumerate().take(NUM_PARAMS) {
            initial_norm[i] = spec.normalize(spec.default);
        }

        for _ in 0..MAX_VOICES {
            let mut v = ForgeVoice::new(sample_rate, delay_mask);
            v.vm.load_program_meta(&program);
            v.vm.snap_params();
            voices_vec.push(v);
        }

        Ok(Self {
            program,
            presets: Vec::new(),
            voices: voices_vec.into_boxed_slice(),
            params_norm: initial_norm,
            next_age: 1,
            sustain_pedal: false,
            pitch_bend_semitones: 0.0,
            pitch_bend_range: 2.0,
            cc_volume: 1.0,
            cc_expression: 1.0,
        })
    }

    pub fn with_presets(mut self, presets: Vec<ForgePreset>) -> Self {
        self.presets = presets;
        self
    }

    pub fn program(&self) -> &ForgeProgram {
        &self.program
    }

    pub fn presets(&self) -> &[ForgePreset] {
        &self.presets
    }

    /// Sets tempo in BPM (`20.0..=300.0`) across all voices for `LoadBpmPhase` sync.
    pub fn set_bpm(&mut self, bpm: f32) {
        for v in self.voices.iter_mut() {
            v.vm.set_bpm(bpm);
        }
    }

    /// Updates sample rate (`16_000..=192_000` Hz) across all voices.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        for v in self.voices.iter_mut() {
            v.vm.set_sample_rate(sample_rate);
        }
    }

    /// Sets a parameter in its native `[min, max]` range (clamped and normalized internally).
    pub fn set_param_native(&mut self, index: usize, value: f32) {
        if let Some(spec) = self.program.param_meta.get(index) {
            let norm = spec.normalize(value);
            self.set_param(index, norm);
        }
    }

    /// Returns the number of currently sounding polyphonic voices.
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    fn allocate_voice_idx(&mut self, pitch: u8) -> usize {
        if let Some((idx, _)) = self
            .voices
            .iter()
            .enumerate()
            .find(|(_, v)| v.active && v.note == pitch)
        {
            return idx;
        }
        if let Some((idx, _)) = self.voices.iter().enumerate().find(|(_, v)| !v.active) {
            return idx;
        }
        // Prefer stealing oldest releasing voice
        if let Some((idx, _)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.gate)
            .min_by_key(|(_, v)| v.age)
        {
            return idx;
        }
        // Steal oldest active voice
        self.voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.age)
            .map_or(0, |(idx, _)| idx)
    }
}

impl BlockInstrument for VibeForgeInstrument {
    fn note_on(&mut self, pitch: u8, vel: u8) {
        if vel == 0 {
            self.note_off(pitch);
            return;
        }
        let idx = self.allocate_voice_idx(pitch);
        let age = self.next_age;
        self.next_age = self.next_age.wrapping_add(1);
        let bend = self.pitch_bend_semitones;
        let vel_norm = (vel as f32 / 127.0).clamp(0.0, 1.0);

        let v = &mut self.voices[idx];
        v.vm.reset();
        v.vm.snap_params();
        v.vm.set_pitch_bend_semitones(bend);
        v.vm.set_midi_note(pitch, vel_norm, true);
        v.note = pitch;
        v.active = true;
        v.gate = true;
        v.sustained = false;
        v.age = age;
        v.quiet_frames = 0;
    }

    fn note_off(&mut self, pitch: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == pitch {
                if self.sustain_pedal {
                    v.sustained = true;
                } else {
                    v.gate = false;
                    v.vm.set_gate(false);
                }
            }
        }
    }

    fn control(&mut self, number: u8, value: u16) {
        if number == PITCH_BEND_CONTROL {
            let norm = ((value.min(16_383) as f32) - 8192.0) / 8192.0;
            let st = norm * self.pitch_bend_range;
            self.pitch_bend_semitones = st;
            for v in self.voices.iter_mut() {
                v.vm.set_pitch_bend_semitones(st);
            }
            return;
        }

        let val7 = (value.min(127) as f32) / 127.0;
        match number {
            7 => {
                self.cc_volume = val7.clamp(0.0, 1.0);
            }
            11 => {
                self.cc_expression = val7.clamp(0.0, 1.0);
            }
            64 => {
                let held = value >= 64;
                self.sustain_pedal = held;
                if !held {
                    for v in self.voices.iter_mut() {
                        if v.active && v.sustained {
                            v.sustained = false;
                            v.gate = false;
                            v.vm.set_gate(false);
                        }
                    }
                }
            }
            120 | 123 => {
                self.all_notes_off();
            }
            _ => {}
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if index < NUM_PARAMS && value.is_finite() {
            let norm = value.clamp(0.0, 1.0);
            self.params_norm[index] = norm;
            for v in self.voices.iter_mut() {
                v.vm.set_param(index, norm);
            }
        }
    }

    fn load_preset(&mut self, preset: usize) {
        if self.presets.is_empty() {
            return;
        }
        let clamped = preset.min(self.presets.len() - 1);
        let values = &self.presets[clamped].params;
        for (i, &val) in values.iter().enumerate().take(NUM_PARAMS) {
            if val.is_finite() {
                let norm = if let Some(spec) = self.program.param_meta.get(i) {
                    if val >= 0.0 && val <= 1.0 && (spec.max > 1.0 || spec.min < 0.0) {
                        // Presets store normalized [0, 1] values
                        val
                    } else {
                        spec.normalize(val)
                    }
                } else {
                    val.clamp(0.0, 1.0)
                };
                self.params_norm[i] = norm;
                for v in self.voices.iter_mut() {
                    v.vm.set_param(i, norm);
                    v.vm.snap_params();
                }
            }
        }
    }

    fn all_notes_off(&mut self) {
        self.sustain_pedal = false;
        for v in self.voices.iter_mut() {
            v.sustained = false;
            v.gate = false;
            v.vm.set_gate(false);
        }
    }

    fn reset(&mut self) {
        self.sustain_pedal = false;
        self.pitch_bend_semitones = 0.0;
        self.cc_volume = 1.0;
        self.cc_expression = 1.0;
        for v in self.voices.iter_mut() {
            v.active = false;
            v.gate = false;
            v.sustained = false;
            v.quiet_frames = 0;
            v.vm.reset();
        }
    }

    fn render_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let total = left.len().min(right.len());
        left[..total].fill(0.0);
        right[..total].fill(0.0);
        if total == 0 {
            return;
        }

        let gain = self.cc_volume * self.cc_expression;
        let zeros = [0.0_f32; SCRATCH_BLOCK];
        let mut tmp_l = [0.0_f32; SCRATCH_BLOCK];
        let mut tmp_r = [0.0_f32; SCRATCH_BLOCK];

        for v in self.voices.iter_mut() {
            if !v.active {
                continue;
            }
            let mut offset = 0usize;
            let mut block_peak = 0.0_f32;
            while offset < total {
                let n = (total - offset).min(SCRATCH_BLOCK);
                v.vm.process_quantum(
                    &self.program,
                    &zeros[..n],
                    &zeros[..n],
                    &mut tmp_l[..n],
                    &mut tmp_r[..n],
                );
                for i in 0..n {
                    let sl = tmp_l[i] * gain;
                    let sr = tmp_r[i] * gain;
                    left[offset + i] += sl;
                    right[offset + i] += sr;
                    let abs_max = sl.abs().max(sr.abs());
                    if abs_max > block_peak {
                        block_peak = abs_max;
                    }
                }
                offset += n;
            }

            if !v.gate && !v.vm.is_voice_active() && block_peak < 1.0e-5 {
                v.quiet_frames = v.quiet_frames.saturating_add(total as u32);
                if v.quiet_frames >= 256 {
                    v.active = false;
                    v.vm.reset();
                }
            } else {
                v.quiet_frames = 0;
            }
        }
    }
}

/// Stereo Vibe Forge audio effect implementing `prowave_engine::BlockEffect`.
#[derive(Clone, Debug)]
pub struct VibeForgeEffect {
    program: ForgeProgram,
    vm: VibeForgeVm,
    latency: usize,
    presets: Vec<ForgePreset>,
}

impl VibeForgeEffect {
    /// Creates a new stereo effect from a validated [`ForgeProgram`].
    pub fn new(program: ForgeProgram, sample_rate: f32) -> Result<Self, ValidationError> {
        validate_program(&program)?;
        let mut vm = VibeForgeVm::new(sample_rate);
        vm.load_program_meta(&program);
        vm.snap_params();
        Ok(Self {
            program,
            vm,
            latency: 0,
            presets: Vec::new(),
        })
    }

    pub fn with_latency(mut self, latency_samples: usize) -> Self {
        self.latency = latency_samples;
        self
    }

    pub fn with_presets(mut self, presets: Vec<ForgePreset>) -> Self {
        self.presets = presets;
        self
    }

    pub fn program(&self) -> &ForgeProgram {
        &self.program
    }

    pub fn vm(&self) -> &VibeForgeVm {
        &self.vm
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.vm.set_sample_rate(sample_rate);
    }

    pub fn set_bpm(&mut self, bpm: f32) {
        self.vm.set_bpm(bpm);
    }
}

impl BlockEffect for VibeForgeEffect {
    fn set_param(&mut self, index: usize, norm: f32) {
        self.vm.set_param(index, norm);
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        self.vm
            .process_quantum(&self.program, in_l, in_r, out_l, out_r);
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn reset(&mut self) {
        self.vm.reset();
    }

    /// Returns `false` so `PluginSlot` (which is capped at `MAX_FX_PARAMS = 32`)
    /// does not truncate or overwrite parameters `32..64`.
    fn takes_settings(&self) -> bool {
        false
    }

    fn boxed_clone(&self) -> Option<Box<dyn BlockEffect>> {
        Some(Box::new(self.clone()))
    }
}
