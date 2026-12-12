// SPDX-License-Identifier: GPL-3.0-only
//! TrackIn and MasterOut modules for EuropaRack.

use crate::math::{abs, exact_tanh};
use crate::modules::{Module, ModuleKind, PortDesc};
use crate::signal::{PortKind, SignalBuffer, BLOCK_FRAMES};

pub struct TrackIn {
    gain: f32,
    pub external_input: [[f32; 2]; BLOCK_FRAMES],
}

impl Default for TrackIn {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackIn {
    pub const fn new() -> Self {
        Self {
            gain: 1.0,
            external_input: [[0.0; 2]; BLOCK_FRAMES],
        }
    }

    pub fn set_external_input(&mut self, audio: &[[f32; 2]; BLOCK_FRAMES]) {
        self.external_input = *audio;
    }
}

const TRACK_IN_OUTPUTS: [PortDesc; 1] = [PortDesc {
    id: 0,
    name: "Audio Out",
    kind: PortKind::Audio,
}];

impl Module for TrackIn {
    fn kind(&self) -> ModuleKind {
        ModuleKind::TrackIn
    }

    fn inputs(&self) -> &[PortDesc] {
        &[]
    }

    fn outputs(&self) -> &[PortDesc] {
        &TRACK_IN_OUTPUTS
    }

    fn param_count(&self) -> usize {
        1
    }

    fn get_param(&self, index: usize) -> f32 {
        if index == 0 {
            self.gain
        } else {
            0.0
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        if index == 0 {
            self.gain = value.clamp(0.0, 4.0);
        }
    }

    fn reset(&mut self) {
        self.external_input = [[0.0; 2]; BLOCK_FRAMES];
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, _inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.is_empty() {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        for f in 0..n {
            outputs[0].audio[f][0] = self.external_input[f][0] * self.gain;
            outputs[0].audio[f][1] = self.external_input[f][1] * self.gain;
        }
    }
}

pub struct MasterOut {
    volume: f32,
    drive: f32,
    dc_x: [f32; 2],
    dc_y: [f32; 2],
    pub peak_meter: [f32; 2],
    pub clipping: bool,
    pub output_frames: [[f32; 2]; BLOCK_FRAMES],
}

impl Default for MasterOut {
    fn default() -> Self {
        Self::new()
    }
}

impl MasterOut {
    pub const fn new() -> Self {
        Self {
            volume: 1.0,
            drive: 1.15,
            dc_x: [0.0, 0.0],
            dc_y: [0.0, 0.0],
            peak_meter: [0.0, 0.0],
            clipping: false,
            output_frames: [[0.0; 2]; BLOCK_FRAMES],
        }
    }

    pub fn peak(&self) -> [f32; 2] {
        self.peak_meter
    }

    pub fn is_clipping(&self) -> bool {
        self.clipping
    }
}

const MASTER_OUT_INPUTS: [PortDesc; 1] = [PortDesc {
    id: 0,
    name: "Audio In",
    kind: PortKind::Audio,
}];

impl Module for MasterOut {
    fn kind(&self) -> ModuleKind {
        ModuleKind::MasterOut
    }

    fn inputs(&self) -> &[PortDesc] {
        &MASTER_OUT_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &[]
    }

    fn param_count(&self) -> usize {
        2
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.volume,
            1 => self.drive,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.volume = value.clamp(0.0, 4.0),
            1 => self.drive = value.clamp(0.1, 10.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.dc_x = [0.0, 0.0];
        self.dc_y = [0.0, 0.0];
        self.peak_meter = [0.0, 0.0];
        self.clipping = false;
        self.output_frames = [[0.0; 2]; BLOCK_FRAMES];
    }

    fn master_frame(&self, frame: usize) -> Option<[f32; 2]> {
        if frame < BLOCK_FRAMES {
            Some(self.output_frames[frame])
        } else {
            None
        }
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], _outputs: &mut [SignalBuffer], frames: usize) {
        let n = frames.clamp(1, BLOCK_FRAMES);
        let mut peak_l = 0.0f32;
        let mut peak_r = 0.0f32;
        let scale = self.volume * self.drive;

        // Warm analog bus saturation (soft-knee tanh headroom + subtle even-harmonic console warmth)
        // followed by a 1-pole DC blocker (R = 0.9993, ~5 Hz @ 48 kHz) so output stays centered & <= 1.0.
        const DC_R: f32 = 0.9993;
        for f in 0..n {
            let in_l = if !inputs.is_empty() {
                inputs[0].audio[f][0]
            } else {
                0.0
            };
            let in_r = if !inputs.is_empty() {
                inputs[0].audio[f][1]
            } else {
                0.0
            };

            let dl = if in_l.is_finite() { in_l * scale } else { 0.0 };
            let dr = if in_r.is_finite() { in_r * scale } else { 0.0 };
            let sat_l = exact_tanh(dl + 0.025 * dl * dl.clamp(-1.5, 1.5));
            let sat_r = exact_tanh(dr + 0.025 * dr * dr.clamp(-1.5, 1.5));

            let dc_l = (sat_l - self.dc_x[0] + DC_R * self.dc_y[0]).clamp(-0.999, 0.999);
            let dc_r = (sat_r - self.dc_x[1] + DC_R * self.dc_y[1]).clamp(-0.999, 0.999);
            self.dc_x = [sat_l, sat_r];
            self.dc_y = [dc_l, dc_r];

            let out_l = if dc_l.is_finite() { dc_l } else { 0.0 };
            let out_r = if dc_r.is_finite() { dc_r } else { 0.0 };

            if abs(out_l) > peak_l {
                peak_l = abs(out_l);
            }
            if abs(out_r) > peak_r {
                peak_r = abs(out_r);
            }

            self.output_frames[f] = [out_l, out_r];
        }

        self.peak_meter = [peak_l, peak_r];
        self.clipping = peak_l >= 0.99 || peak_r >= 0.99;
    }
}
