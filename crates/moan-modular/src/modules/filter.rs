// SPDX-License-Identifier: GPL-3.0-only
//! LadderVcf (TPT ZDF 4-pole with per-stage tanh) and StateVariableVcf (SimdCytomicSvf4) modules.

use symp_dsp::simd_core::{F32x4, SimdCytomicSvf4};

use crate::math::{cv_to_freq, soft_clip, tan, PI};
use crate::modules::{Module, ModuleKind, PortDesc};
use crate::signal::{PortKind, SignalBuffer, BLOCK_FRAMES, MAX_POLY, RATE};

pub struct LadderVcf {
    cutoff_hz: f32,
    resonance: f32, // 0.0..1.0
    drive: f32,     // 0.5..4.0
    cutoff_attenuverter: f32,
    res_attenuverter: f32,
    // 4 TPT integrator states per stereo channel, per poly voice
    s: [[[f32; 4]; 2]; MAX_POLY],
}

impl Default for LadderVcf {
    fn default() -> Self {
        Self::new()
    }
}

impl LadderVcf {
    pub const fn new() -> Self {
        Self {
            cutoff_hz: 1000.0,
            resonance: 0.2,
            drive: 1.0,
            cutoff_attenuverter: 1.0,
            res_attenuverter: 0.0,
            s: [[[0.0; 4]; 2]; MAX_POLY],
        }
    }
}

const LADDER_INPUTS: [PortDesc; 3] = [
    PortDesc {
        id: 0,
        name: "Audio In",
        kind: PortKind::Audio,
    },
    PortDesc {
        id: 1,
        name: "Cutoff CV",
        kind: PortKind::PitchCv,
    },
    PortDesc {
        id: 2,
        name: "Resonance CV",
        kind: PortKind::ModCv,
    },
];

const LADDER_OUTPUTS: [PortDesc; 1] = [PortDesc {
    id: 0,
    name: "Audio Out",
    kind: PortKind::Audio,
}];

impl Module for LadderVcf {
    fn kind(&self) -> ModuleKind {
        ModuleKind::LadderVcf
    }

    fn inputs(&self) -> &[PortDesc] {
        &LADDER_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &LADDER_OUTPUTS
    }

    fn param_count(&self) -> usize {
        5
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.cutoff_hz,
            1 => self.resonance,
            2 => self.drive,
            3 => self.cutoff_attenuverter,
            4 => self.res_attenuverter,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.cutoff_hz = value.clamp(20.0, 20_000.0),
            1 => self.resonance = value.clamp(0.0, 1.0),
            2 => self.drive = value.clamp(0.5, 4.0),
            3 => self.cutoff_attenuverter = value.clamp(-2.0, 2.0),
            4 => self.res_attenuverter = value.clamp(-1.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.s = [[[0.0; 4]; 2]; MAX_POLY];
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.is_empty() {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);

        let poly_ch = inputs
            .iter()
            .map(|b| if b.connected { b.poly_channels } else { 1 })
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_POLY as u8) as usize;
        outputs[0].poly_channels = poly_ch as u8;

        for ch in 0..poly_ch {
            for f in 0..n {
                let in_audio = if !inputs.is_empty() {
                    inputs[0].get_audio(f)
                } else {
                    [0.0, 0.0]
                };
                let cutoff_mod = if inputs.len() > 1 {
                    inputs[1].get_cv(ch, f) * self.cutoff_attenuverter
                } else {
                    0.0
                };
                let res_mod = if inputs.len() > 2 {
                    inputs[2].get_cv(ch, f) * 0.1 * self.res_attenuverter
                } else {
                    0.0
                };

                let effective_cutoff =
                    (self.cutoff_hz * cv_to_freq(cutoff_mod) / 261.6256).clamp(20.0, (RATE as f32) * 0.44);
                let effective_res = (self.resonance + res_mod).clamp(0.0, 0.99);

                // TPT ZDF 4-pole transistor ladder coefficients
                let g = tan(PI * effective_cutoff / (RATE as f32)).clamp(0.0005, 3.0);
                let g1 = g / (1.0 + g);
                let g2 = g1 * g1;
                let g3 = g2 * g1;
                let g4 = g2 * g2;
                let k = 4.0 * effective_res;

                let mut out_stereo = [0.0f32; 2];

                for c in 0..2 {
                    let x = soft_clip(in_audio[c] * self.drive);
                    let s = &mut self.s[ch][c];

                    // Zero-delay-feedback estimate from the 4 integrator states
                    let big_s = g3 * s[0] + g2 * s[1] + g1 * s[2] + s[3];
                    let u = (x - k * soft_clip(big_s)) / (1.0 + k * g4);

                    // 4 cascaded TPT 1-pole stages with per-stage tanh saturation
                    let mut sig = soft_clip(u);
                    for stage in 0..4 {
                        let v = g1 * (sig - s[stage]);
                        let y = soft_clip(v + s[stage]);
                        s[stage] = y + v;
                        if !s[stage].is_finite() {
                            s[stage] = 0.0;
                        }
                        sig = y;
                    }

                    out_stereo[c] = soft_clip(sig);
                }

                if ch == 0 {
                    outputs[0].set_audio(f, out_stereo);
                }
                outputs[0].set_cv(ch, f, out_stereo[0] * 5.0);
            }
        }
    }
}

pub struct StateVariableVcf {
    cutoff_hz: f32,
    res_q: f32,
    // 8 x 4-wide SIMD Cytomic SVF banks = 32 lanes = 16 stereo voices (L0, R0, L1, R1 per bank)
    svf_simd: [SimdCytomicSvf4; 8],
}

impl Default for StateVariableVcf {
    fn default() -> Self {
        Self::new()
    }
}

impl StateVariableVcf {
    pub fn new() -> Self {
        Self {
            cutoff_hz: 2000.0,
            res_q: 1.0,
            svf_simd: [SimdCytomicSvf4::new(); 8],
        }
    }
}

const SVF_INPUTS: [PortDesc; 3] = [
    PortDesc {
        id: 0,
        name: "Audio In",
        kind: PortKind::Audio,
    },
    PortDesc {
        id: 1,
        name: "Cutoff CV",
        kind: PortKind::PitchCv,
    },
    PortDesc {
        id: 2,
        name: "Resonance CV",
        kind: PortKind::ModCv,
    },
];

const SVF_OUTPUTS: [PortDesc; 4] = [
    PortDesc {
        id: 0,
        name: "Lowpass Out",
        kind: PortKind::Audio,
    },
    PortDesc {
        id: 1,
        name: "Bandpass Out",
        kind: PortKind::Audio,
    },
    PortDesc {
        id: 2,
        name: "Highpass Out",
        kind: PortKind::Audio,
    },
    PortDesc {
        id: 3,
        name: "Notch Out",
        kind: PortKind::Audio,
    },
];

impl Module for StateVariableVcf {
    fn kind(&self) -> ModuleKind {
        ModuleKind::StateVariableVcf
    }

    fn inputs(&self) -> &[PortDesc] {
        &SVF_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &SVF_OUTPUTS
    }

    fn param_count(&self) -> usize {
        2
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.cutoff_hz,
            1 => self.res_q,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.cutoff_hz = value.clamp(20.0, 20_000.0),
            1 => self.res_q = value.clamp(0.5, 10.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        for svf in &mut self.svf_simd {
            svf.clear();
        }
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 4 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);

        let poly_ch = inputs
            .iter()
            .map(|b| if b.connected { b.poly_channels } else { 1 })
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_POLY as u8) as usize;

        for out in outputs.iter_mut() {
            out.poly_channels = poly_ch as u8;
        }

        let pairs = (poly_ch + 1) / 2;
        for pair in 0..pairs {
            let ch0 = pair * 2;
            let ch1 = (pair * 2 + 1).min(poly_ch - 1);
            let svf = &mut self.svf_simd[pair];

            for f in 0..n {
                let in_audio = if !inputs.is_empty() {
                    inputs[0].get_audio(f)
                } else {
                    [0.0, 0.0]
                };

                let cutoff_mod0 = if inputs.len() > 1 {
                    inputs[1].get_cv(ch0, f)
                } else {
                    0.0
                };
                let q_mod0 = if inputs.len() > 2 {
                    inputs[2].get_cv(ch0, f) * 0.2
                } else {
                    0.0
                };
                let fc0 = (self.cutoff_hz * cv_to_freq(cutoff_mod0) / 261.6256).clamp(20.0, 20_000.0);
                let q0 = (self.res_q + q_mod0).clamp(0.5, 18.0);

                let cutoff_mod1 = if inputs.len() > 1 {
                    inputs[1].get_cv(ch1, f)
                } else {
                    0.0
                };
                let q_mod1 = if inputs.len() > 2 {
                    inputs[2].get_cv(ch1, f) * 0.2
                } else {
                    0.0
                };
                let fc1 = (self.cutoff_hz * cv_to_freq(cutoff_mod1) / 261.6256).clamp(20.0, 20_000.0);
                let q1 = (self.res_q + q_mod1).clamp(0.5, 18.0);

                svf.set_params([fc0, fc0, fc1, fc1], [q0, q0, q1, q1], RATE as f32);
                let x = F32x4::from_array([in_audio[0], in_audio[1], in_audio[0], in_audio[1]]);
                let (lp_v, bp_v, hp_v) = svf.process_all(x);
                let notch_v = hp_v + lp_v;

                let lp_a = lp_v.to_array();
                let bp_a = bp_v.to_array();
                let hp_a = hp_v.to_array();
                let no_a = notch_v.to_array();

                let lp0 = [soft_clip(lp_a[0]), soft_clip(lp_a[1])];
                let bp0 = [soft_clip(bp_a[0]), soft_clip(bp_a[1])];
                let hp0 = [soft_clip(hp_a[0]), soft_clip(hp_a[1])];
                let no0 = [soft_clip(no_a[0]), soft_clip(no_a[1])];

                if ch0 == 0 {
                    outputs[0].set_audio(f, lp0);
                    outputs[1].set_audio(f, bp0);
                    outputs[2].set_audio(f, hp0);
                    outputs[3].set_audio(f, no0);
                }
                outputs[0].set_cv(ch0, f, lp0[0] * 5.0);
                outputs[1].set_cv(ch0, f, bp0[0] * 5.0);
                outputs[2].set_cv(ch0, f, hp0[0] * 5.0);
                outputs[3].set_cv(ch0, f, no0[0] * 5.0);

                if ch0 != pair * 2 + 1 && pair * 2 + 1 < poly_ch {
                    let c1 = pair * 2 + 1;
                    outputs[0].set_cv(c1, f, soft_clip(lp_a[2]) * 5.0);
                    outputs[1].set_cv(c1, f, soft_clip(bp_a[2]) * 5.0);
                    outputs[2].set_cv(c1, f, soft_clip(hp_a[2]) * 5.0);
                    outputs[3].set_cv(c1, f, soft_clip(no_a[2]) * 5.0);
                }
            }
        }
    }
}
