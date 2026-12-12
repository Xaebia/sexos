// SPDX-License-Identifier: GPL-3.0-only
//! East Coast & Utility/FX Modules for EuropaRack (`moan-modular`):
//! - `AttenuverterOffset` (24): 4-channel polar attenuverter (-2..+2) + DC offset (-10V..+10V) + cascaded mix bus
//! - `BooleanLogic` (25): 2-input A/B comparator + AND, OR, XOR, NAND, Min, Max
//! - `StereoGranularReverb` (26): Stereo granular diffuser + 8-channel Hadamard FDN shimmer reverb

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

#[allow(unused_imports)]
use symp_dsp::no_std_math::FloatExt;

use crate::math::{cos, soft_clip, PI};
use crate::modules::{Module, ModuleKind, PortDesc};
use crate::signal::{PortKind, SignalBuffer, BLOCK_FRAMES};

// ============================================================================
// 24. AttenuverterOffset — Quad Polar Attenuverter & DC Offset + Mix Bus
// ============================================================================

pub struct AttenuverterOffset {
    atten: [f32; 4],  // -2.0..+2.0
    offset: [f32; 4], // -10.0..+10.0 V
}

impl Default for AttenuverterOffset {
    fn default() -> Self {
        Self::new()
    }
}

impl AttenuverterOffset {
    pub const fn new() -> Self {
        Self {
            atten: [1.0; 4],
            offset: [0.0; 4],
        }
    }
}

const ATTEN_INPUTS: [PortDesc; 4] = [
    PortDesc { id: 0, name: "Ch 1 In", kind: PortKind::ModCv },
    PortDesc { id: 1, name: "Ch 2 In", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Ch 3 In", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Ch 4 In", kind: PortKind::ModCv },
];

const ATTEN_OUTPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Ch 1 Out", kind: PortKind::ModCv },
    PortDesc { id: 1, name: "Ch 2 Out", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Ch 3 Out", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Ch 4 Out", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "Mix Bus Out", kind: PortKind::ModCv },
];

impl Module for AttenuverterOffset {
    fn kind(&self) -> ModuleKind {
        ModuleKind::AttenuverterOffset
    }

    fn inputs(&self) -> &[PortDesc] {
        &ATTEN_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &ATTEN_OUTPUTS
    }

    fn param_count(&self) -> usize {
        8
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0..=3 => self.atten[index],
            4..=7 => self.offset[index - 4],
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0..=3 => self.atten[index] = value.clamp(-2.0, 2.0),
            4..=7 => self.offset[index - 4] = value.clamp(-10.0, 10.0),
            _ => {}
        }
    }

    fn reset(&mut self) {}

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 5 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);

        for f in 0..n {
            let mut sum = 0.0_f32;
            for ch in 0..4 {
                let x = if ch < inputs.len() { inputs[ch].get_cv(0, f) } else { 0.0 };
                let y = (x * self.atten[ch] + self.offset[ch]).clamp(-12.0, 12.0);
                outputs[ch].set_cv(0, f, y);
                sum += y;
            }
            outputs[4].set_cv(0, f, sum.clamp(-12.0, 12.0));
        }
    }
}

// ============================================================================
// 25. BooleanLogic — Gate & Analog Voltage Comparator Logic
// ============================================================================

pub struct BooleanLogic {
    thresh_a: f32,
    thresh_b: f32,
}

impl Default for BooleanLogic {
    fn default() -> Self {
        Self::new()
    }
}

impl BooleanLogic {
    pub const fn new() -> Self {
        Self {
            thresh_a: 1.5,
            thresh_b: 1.5,
        }
    }
}

const LOGIC_INPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "A In", kind: PortKind::ModCv },
    PortDesc { id: 1, name: "B In", kind: PortKind::ModCv },
];

const LOGIC_OUTPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "AND Out", kind: PortKind::Gate },
    PortDesc { id: 1, name: "OR Out", kind: PortKind::Gate },
    PortDesc { id: 2, name: "XOR Out", kind: PortKind::Gate },
    PortDesc { id: 3, name: "NAND Out", kind: PortKind::Gate },
    PortDesc { id: 4, name: "Min (A,B)", kind: PortKind::ModCv },
    PortDesc { id: 5, name: "Max (A,B)", kind: PortKind::ModCv },
];

impl Module for BooleanLogic {
    fn kind(&self) -> ModuleKind {
        ModuleKind::BooleanLogic
    }

    fn inputs(&self) -> &[PortDesc] {
        &LOGIC_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &LOGIC_OUTPUTS
    }

    fn param_count(&self) -> usize {
        2
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.thresh_a,
            1 => self.thresh_b,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.thresh_a = value.clamp(-5.0, 5.0),
            1 => self.thresh_b = value.clamp(-5.0, 5.0),
            _ => {}
        }
    }

    fn reset(&mut self) {}

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 6 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);

        for f in 0..n {
            let a = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let b = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };

            let ba = a >= self.thresh_a;
            let bb = b >= self.thresh_b;

            outputs[0].set_cv(0, f, if ba && bb { 10.0 } else { 0.0 });
            outputs[1].set_cv(0, f, if ba || bb { 10.0 } else { 0.0 });
            outputs[2].set_cv(0, f, if ba ^ bb { 10.0 } else { 0.0 });
            outputs[3].set_cv(0, f, if !(ba && bb) { 10.0 } else { 0.0 });
            outputs[4].set_cv(0, f, a.min(b));
            outputs[5].set_cv(0, f, a.max(b));
        }
    }
}

// ============================================================================
// 26. StereoGranularReverb — Stereo Granular Diffuser + 8-Ch Hadamard FDN
// ============================================================================

const FDN_CH: usize = 8;
const FDN_MAX_LEN: usize = 4096;
const FDN_BASE_DELAYS: [usize; FDN_CH] = [541, 677, 811, 967, 1151, 1361, 1597, 1871];
const DIFF_BUF_LEN: usize = 16_384;

#[derive(Clone, Copy)]
struct DiffuserGrain {
    pos: f32,
    phase: f32,
    inc_phase: f32,
    speed: f32,
    pan: f32,
}

pub struct StereoGranularReverb {
    size: f32,
    decay: f32,
    shimmer: f32,
    freeze: bool,
    mix: f32,

    diff_buf_l: Vec<f32>,
    diff_buf_r: Vec<f32>,
    diff_write: usize,
    grains: [DiffuserGrain; 8],

    fdn_lines: Vec<f32>, // FDN_CH * FDN_MAX_LEN
    fdn_pos: [usize; FDN_CH],
    fdn_lp: [f32; FDN_CH],
    shimmer_phase: f32,
    shimmer_buf: Vec<f32>, // 2048-sample octave-up pitch shifter buffer
    shimmer_write: usize,
}

impl Default for StereoGranularReverb {
    fn default() -> Self {
        Self::new()
    }
}

impl StereoGranularReverb {
    pub fn new() -> Self {
        let mut grains = [DiffuserGrain {
            pos: 0.0,
            phase: 0.0,
            inc_phase: 1.0 / 2400.0,
            speed: 1.0,
            pan: 0.5,
        }; 8];
        for (i, g) in grains.iter_mut().enumerate() {
            g.phase = (i as f32) / 8.0;
            g.pos = (i as f32) * 512.0;
            g.pan = if i % 2 == 0 { 0.25 } else { 0.75 };
        }

        Self {
            size: 0.65,
            decay: 0.78,
            shimmer: 0.25,
            freeze: false,
            mix: 0.35,
            diff_buf_l: vec![0.0; DIFF_BUF_LEN],
            diff_buf_r: vec![0.0; DIFF_BUF_LEN],
            diff_write: 0,
            grains,
            fdn_lines: vec![0.0; FDN_CH * FDN_MAX_LEN],
            fdn_pos: [0; FDN_CH],
            fdn_lp: [0.0; FDN_CH],
            shimmer_phase: 0.0,
            shimmer_buf: vec![0.0; 2048],
            shimmer_write: 0,
        }
    }

    #[inline]
    fn read_ring(buf: &[f32], pos: f32) -> f32 {
        let len = buf.len();
        let mask = len - 1;
        let idx0 = (pos as usize) & mask;
        let idx1 = (idx0 + 1) & mask;
        let frac = pos - (pos as usize) as f32;
        buf[idx0] + (buf[idx1] - buf[idx0]) * frac
    }
}

const SGR_INPUTS: [PortDesc; 4] = [
    PortDesc { id: 0, name: "Audio In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Size CV", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Decay CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Mix CV", kind: PortKind::ModCv },
];

const SGR_OUTPUTS: [PortDesc; 1] = [
    PortDesc { id: 0, name: "Audio Out", kind: PortKind::Audio },
];

impl Module for StereoGranularReverb {
    fn kind(&self) -> ModuleKind {
        ModuleKind::StereoGranularReverb
    }

    fn inputs(&self) -> &[PortDesc] {
        &SGR_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &SGR_OUTPUTS
    }

    fn param_count(&self) -> usize {
        5
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.size,
            1 => self.decay,
            2 => self.shimmer,
            3 => if self.freeze { 1.0 } else { 0.0 },
            4 => self.mix,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.size = value.clamp(0.1, 1.0),
            1 => self.decay = value.clamp(0.05, 0.98),
            2 => self.shimmer = value.clamp(0.0, 1.0),
            3 => self.freeze = value >= 0.5,
            4 => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.diff_buf_l.fill(0.0);
        self.diff_buf_r.fill(0.0);
        self.fdn_lines.fill(0.0);
        self.fdn_lp = [0.0; FDN_CH];
        self.fdn_pos = [0; FDN_CH];
        self.shimmer_buf.fill(0.0);
        self.diff_write = 0;
        self.shimmer_write = 0;
        self.shimmer_phase = 0.0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.is_empty() {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let diff_mask = DIFF_BUF_LEN - 1;
        let shim_len = self.shimmer_buf.len();
        let shim_mask = shim_len - 1;

        for f in 0..n {
            let in_audio = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let size_cv = if inputs.len() > 1 { inputs[1].get_cv(0, f) * 0.05 } else { 0.0 };
            let decay_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.05 } else { 0.0 };
            let mix_cv = if inputs.len() > 3 { inputs[3].get_cv(0, f) * 0.1 } else { 0.0 };

            let eff_size = (self.size + size_cv).clamp(0.15, 1.4);
            let eff_decay = if self.freeze {
                0.999
            } else {
                (self.decay + decay_cv).clamp(0.05, 0.96)
            };
            let eff_mix = (self.mix + mix_cv).clamp(0.0, 1.0);

            if !self.freeze {
                self.diff_buf_l[self.diff_write] = in_audio[0];
                self.diff_buf_r[self.diff_write] = in_audio[1];
                self.diff_write = (self.diff_write + 1) & diff_mask;
            }

            // 8-grain diffuser cloud
            let mut gran_l = 0.0_f32;
            let mut gran_r = 0.0_f32;
            for (gi, g) in self.grains.iter_mut().enumerate() {
                g.phase += g.inc_phase;
                if g.phase >= 1.0 {
                    g.phase -= 1.0;
                    let spread = (gi as f32 + 1.0) * 430.0 * eff_size;
                    g.pos = ((self.diff_write as f32) - spread).rem_euclid(DIFF_BUF_LEN as f32);
                    g.speed = if gi % 3 == 0 && self.shimmer > 0.1 { 2.0 } else { 1.0 };
                }
                let win = 0.5 * (1.0 - cos(2.0 * PI * g.phase));
                let gl = Self::read_ring(&self.diff_buf_l, g.pos);
                let gr = Self::read_ring(&self.diff_buf_r, g.pos);
                g.pos = (g.pos + g.speed).rem_euclid(DIFF_BUF_LEN as f32);
                gran_l += gl * win * (1.0 - g.pan) * 0.32;
                gran_r += gr * win * g.pan * 0.32;
            }

            // Octave-up shimmer delay tap on FDN sum
            self.shimmer_phase += 1.0 / 1024.0;
            if self.shimmer_phase >= 1.0 {
                self.shimmer_phase -= 1.0;
            }
            let p_a = self.shimmer_phase;
            let p_b = if p_a >= 0.5 { p_a - 0.5 } else { p_a + 0.5 };
            let win_a = 1.0 - 2.0 * (p_a - 0.5).abs();
            let win_b = 1.0 - 2.0 * (p_b - 0.5).abs();
            let tap_a = ((self.shimmer_write as f32) - p_a * 1024.0).rem_euclid(shim_len as f32);
            let tap_b = ((self.shimmer_write as f32) - p_b * 1024.0).rem_euclid(shim_len as f32);
            let shim_sig = Self::read_ring(&self.shimmer_buf, tap_a) * win_a
                + Self::read_ring(&self.shimmer_buf, tap_b) * win_b;

            // Read 8 FDN delay lines
            let mut x = [0.0_f32; FDN_CH];
            for c in 0..FDN_CH {
                let dlen = ((FDN_BASE_DELAYS[c] as f32 * eff_size) as usize).clamp(32, FDN_MAX_LEN - 1);
                let rpos = (self.fdn_pos[c] + FDN_MAX_LEN - dlen) % FDN_MAX_LEN;
                let raw = self.fdn_lines[c * FDN_MAX_LEN + rpos];
                // Gentle HF damping when not frozen
                let damp = if self.freeze { 0.01 } else { 0.25 };
                self.fdn_lp[c] += (raw - self.fdn_lp[c]) * damp;
                x[c] = self.fdn_lp[c];
            }

            // 8x8 Fast Walsh-Hadamard transform (normalized by 1/sqrt(8) = 0.353553)
            let mut h = x;
            // Stage 1: stride 1
            for i in (0..8).step_by(2) {
                let a = h[i];
                let b = h[i + 1];
                h[i] = a + b;
                h[i + 1] = a - b;
            }
            // Stage 2: stride 2
            for base in (0..8).step_by(4) {
                for j in 0..2 {
                    let a = h[base + j];
                    let b = h[base + j + 2];
                    h[base + j] = a + b;
                    h[base + j + 2] = a - b;
                }
            }
            // Stage 3: stride 4
            for j in 0..4 {
                let a = h[j];
                let b = h[j + 4];
                h[j] = (a + b) * 0.353_553_38;
                h[j + 4] = (a - b) * 0.353_553_38;
            }

            let inj_l = if self.freeze { 0.0 } else { gran_l + in_audio[0] * 0.35 };
            let inj_r = if self.freeze { 0.0 } else { gran_r + in_audio[1] * 0.35 };

            let mut fdn_sum = 0.0_f32;
            for c in 0..FDN_CH {
                let inj = if c % 2 == 0 { inj_l } else { inj_r };
                let shim_fb = if self.freeze { 0.0 } else { shim_sig * self.shimmer * 0.35 };
                let mut write_val = inj + h[c] * eff_decay + shim_fb;
                if write_val.abs() < 1e-24 || !write_val.is_finite() {
                    write_val = 0.0;
                }
                write_val = soft_clip(write_val);
                self.fdn_lines[c * FDN_MAX_LEN + self.fdn_pos[c]] = write_val;
                self.fdn_pos[c] = (self.fdn_pos[c] + 1) % FDN_MAX_LEN;
                fdn_sum += x[c];
            }

            self.shimmer_buf[self.shimmer_write] = soft_clip(fdn_sum * 0.2);
            self.shimmer_write = (self.shimmer_write + 1) & shim_mask;

            let wet_l = soft_clip((x[0] + x[2] + x[4] + x[6]) * 0.35 + gran_l * 0.45);
            let wet_r = soft_clip((x[1] + x[3] + x[5] + x[7]) * 0.35 + gran_r * 0.45);

            let out_l = in_audio[0] * (1.0 - eff_mix) + wet_l * eff_mix;
            let out_r = in_audio[1] * (1.0 - eff_mix) + wet_r * eff_mix;

            outputs[0].set_audio(f, [out_l, out_r]);
            outputs[0].set_cv(0, f, out_l * 5.0);
        }
    }
}
