// SPDX-License-Identifier: GPL-3.0-only
//! Authentic West Coast Synthesis Modules for EuropaRack (`moan-modular`):
//! - `ComplexDualOsc` (19): Carrier + Modulator VCO with Thru-Zero Linear FM, Exp FM, Symmetry, Wave Shape, Hard/Soft Sync
//! - `DualVactrolLpg` (20): Nonlinear optocoupler LDR memory ODE + Lowpass/VCA/Both + Strike + LED telemetry
//! - `DualSlopeGen` (21): Dual Universal Slope Generator (Rise, Fall, Log/Lin/Exp Curve, Cycle, EOR/EOF)
//! - `SourceOfUncertainty` (22): Fluctuating, Quantized (`N+1`), Stored S&H, White & Pink Noise
//! - `TouchplateSequencer` (23): 8/16-stage CV-addressable kinesthetic pressure/pitch/pulse sequencer

#[allow(unused_imports)]
use symp_dsp::no_std_math::FloatExt;
use symp_dsp::primitives::{CytomicSvf, SvfMode};

use crate::math::{abs, clamp, cv_to_freq, exp, exp2, powf, sin, soft_clip, TWO_PI};
use crate::modules::{Module, ModuleKind, PortDesc};
use crate::signal::{PortKind, SignalBuffer, BLOCK_FRAMES, MAX_POLY, RATE};

// ============================================================================
// 19. ComplexDualOsc — Thru-Zero FM Dual Complex Oscillator
// ============================================================================

pub struct ComplexDualOsc {
    carrier_hz: f32,
    mod_ratio: f32,
    lin_fm_index: f32,
    exp_fm_depth: f32,
    shape: f32,       // 0=Sine .. 1=Tri .. 2=Saw .. 3=Square
    symmetry: f32,    // 0.05..0.95
    sync_mode: u8,    // 0=Off, 1=Soft, 2=Hard
    wavefold: f32,    // 0.0..6.0
    mod_to_car: f32,  // 0.0..8.0
    detune_st: f32,   // -12.0..12.0
    car_phase: [f32; MAX_POLY],
    mod_phase: [f32; MAX_POLY],
    last_sync: [f32; MAX_POLY],
    sync_dir: [f32; MAX_POLY],
}

impl Default for ComplexDualOsc {
    fn default() -> Self {
        Self::new()
    }
}

impl ComplexDualOsc {
    pub const fn new() -> Self {
        Self {
            carrier_hz: 261.6256,
            mod_ratio: 1.0,
            lin_fm_index: 1.5,
            exp_fm_depth: 0.0,
            shape: 0.0,
            symmetry: 0.5,
            sync_mode: 0,
            wavefold: 0.8,
            mod_to_car: 1.2,
            detune_st: 0.0,
            car_phase: [0.0; MAX_POLY],
            mod_phase: [0.0; MAX_POLY],
            last_sync: [0.0; MAX_POLY],
            sync_dir: [1.0; MAX_POLY],
        }
    }

    #[inline]
    fn warp_phase(p: f32, sym: f32) -> f32 {
        let s = sym.clamp(0.05, 0.95);
        if p < s {
            0.5 * (p / s)
        } else {
            0.5 + 0.5 * ((p - s) / (1.0 - s))
        }
    }

    #[inline]
    fn eval_morphed_wave(p: f32, shape: f32) -> f32 {
        let sine = sin(p * TWO_PI);
        let tri = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
        let saw = 2.0 * p - 1.0;
        let sq = if p < 0.5 { 1.0 } else { -1.0 };

        let sh = shape.clamp(0.0, 3.0);
        if sh < 1.0 {
            sine * (1.0 - sh) + tri * sh
        } else if sh < 2.0 {
            let t = sh - 1.0;
            tri * (1.0 - t) + saw * t
        } else {
            let t = sh - 2.0;
            saw * (1.0 - t) + sq * t
        }
    }

    #[inline]
    fn wrap_phase_tz(mut p: f32) -> f32 {
        // Supports negative instantaneous frequencies for true Thru-Zero FM
        p -= p.floor();
        if p >= 1.0 {
            p -= 1.0;
        } else if p < 0.0 {
            p += 1.0;
        }
        p
    }
}

const CDO_INPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 1, name: "TZ Lin FM In", kind: PortKind::Audio },
    PortDesc { id: 2, name: "Exp FM CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "FM Index CV", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "Timbre/Sym CV", kind: PortKind::ModCv },
    PortDesc { id: 5, name: "Sync In", kind: PortKind::Gate },
];

const CDO_OUTPUTS: [PortDesc; 3] = [
    PortDesc { id: 0, name: "Principal Out", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Modulator Out", kind: PortKind::Audio },
    PortDesc { id: 2, name: "Timbre Fold Out", kind: PortKind::Audio },
];

impl Module for ComplexDualOsc {
    fn kind(&self) -> ModuleKind {
        ModuleKind::ComplexDualOsc
    }

    fn inputs(&self) -> &[PortDesc] {
        &CDO_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &CDO_OUTPUTS
    }

    fn param_count(&self) -> usize {
        10
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.carrier_hz,
            1 => self.mod_ratio,
            2 => self.lin_fm_index,
            3 => self.exp_fm_depth,
            4 => self.shape,
            5 => self.symmetry,
            6 => self.sync_mode as f32,
            7 => self.wavefold,
            8 => self.mod_to_car,
            9 => self.detune_st,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.carrier_hz = value.clamp(20.0, 4000.0),
            1 => self.mod_ratio = value.clamp(0.125, 16.0),
            2 => self.lin_fm_index = value.clamp(0.0, 10.0),
            3 => self.exp_fm_depth = value.clamp(-2.0, 2.0),
            4 => self.shape = value.clamp(0.0, 3.0),
            5 => self.symmetry = value.clamp(0.05, 0.95),
            6 => self.sync_mode = value.clamp(0.0, 2.0) as u8,
            7 => self.wavefold = value.clamp(0.0, 6.0),
            8 => self.mod_to_car = value.clamp(0.0, 8.0),
            9 => self.detune_st = value.clamp(-12.0, 12.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.car_phase = [0.0; MAX_POLY];
        self.mod_phase = [0.0; MAX_POLY];
        self.last_sync = [0.0; MAX_POLY];
        self.sync_dir = [1.0; MAX_POLY];
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 3 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let poly_ch = if !inputs.is_empty() {
            inputs[0].poly_channels.clamp(1, MAX_POLY as u8) as usize
        } else {
            1
        };
        for out in outputs.iter_mut() {
            out.poly_channels = poly_ch as u8;
        }

        let sr = RATE as f32;
        let detune_oct = self.detune_st / 12.0;

        for ch in 0..poly_ch {
            let mut cp = self.car_phase[ch];
            let mut mp = self.mod_phase[ch];
            let mut sync_dir = self.sync_dir[ch];

            for f in 0..n {
                let pitch_cv = if !inputs.is_empty() { inputs[0].get_cv(ch, f) } else { 0.0 };
                let ext_lin_fm = if inputs.len() > 1 { inputs[1].get_audio(f)[0] } else { 0.0 };
                let exp_fm_cv = if inputs.len() > 2 { inputs[2].get_cv(ch, f) * 0.2 } else { 0.0 };
                let idx_cv = if inputs.len() > 3 { inputs[3].get_cv(ch, f) * 0.2 } else { 0.0 };
                let sym_cv = if inputs.len() > 4 { inputs[4].get_cv(ch, f) * 0.05 } else { 0.0 };
                let sync_cv = if inputs.len() > 5 { inputs[5].get_cv(ch, f) } else { 0.0 };

                if sync_cv >= 2.5 && self.last_sync[ch] < 2.5 {
                    match self.sync_mode {
                        1 => sync_dir = -sync_dir, // Soft / reversing sync
                        2 => cp = 0.0,             // Hard sync
                        _ => {}
                    }
                }
                self.last_sync[ch] = sync_cv;

                let exp_mod = exp_fm_cv * self.exp_fm_depth;
                let base_freq = (self.carrier_hz * (cv_to_freq(pitch_cv + detune_oct + exp_mod) / 261.6256))
                    .clamp(10.0, sr * 0.45);
                let mod_freq = (base_freq * self.mod_ratio).clamp(0.5, sr * 0.45);

                // Modulator runs first
                let mod_dt = mod_freq / sr;
                mp = Self::wrap_phase_tz(mp + mod_dt);
                let mod_sig = sin(mp * TWO_PI);

                // Thru-Zero Linear FM: carrier frequency can cross 0 Hz smoothly
                let fm_index = (self.lin_fm_index + idx_cv).clamp(0.0, 12.0);
                let int_index = (self.mod_to_car + idx_cv * 0.5).clamp(0.0, 10.0);
                let tz_mod = ext_lin_fm * fm_index + mod_sig * int_index;
                let car_dt = (base_freq / sr) * (1.0 + tz_mod) * sync_dir;
                cp = Self::wrap_phase_tz(cp + car_dt);

                let sym = (self.symmetry + sym_cv).clamp(0.05, 0.95);
                let warped = Self::warp_phase(cp, sym);
                let principal = Self::eval_morphed_wave(warped, self.shape);

                let fold_drive = 1.0 + (self.wavefold + sym_cv * 4.0).clamp(0.0, 8.0);
                let folded = soft_clip(sin(principal * fold_drive * 1.4) + 0.25 * principal);

                if ch == 0 {
                    outputs[0].set_audio_mono(f, principal * 0.85);
                    outputs[1].set_audio_mono(f, mod_sig * 0.85);
                    outputs[2].set_audio_mono(f, folded * 0.85);
                }
                outputs[0].set_cv(ch, f, principal * 5.0);
                outputs[1].set_cv(ch, f, mod_sig * 5.0);
                outputs[2].set_cv(ch, f, folded * 5.0);
            }

            self.car_phase[ch] = cp;
            self.mod_phase[ch] = mp;
            self.sync_dir[ch] = sync_dir;
        }
    }
}

// ============================================================================
// 20. DualVactrolLpg — Nonlinear Optocoupler LDR Memory ODE Lowpass Gate
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct VactrolChannelState {
    mode: u8,         // 0 = Lowpass, 1 = Vca, 2 = Both
    offset: f32,      // 0.0..1.0
    damping: f32,     // 0.0..1.0 -> 80ms..1500ms dark recovery memory
    resonance: f32,   // 0.5..4.0
    g_ldr: f32,       // Current normalized LDR conductance (0..1)
    mem_charge: f32,  // Photoconductor hysteresis memory (slow tail after bright pulse)
    strike_env: f32,  // LED pulse charge from Strike trigger
    last_strike: f32, // Edge detector
    led_brightness: f32,
    svf: CytomicSvf,
}

impl VactrolChannelState {
    fn new() -> Self {
        Self {
            mode: 2,
            offset: 0.0,
            damping: 0.45,
            resonance: 0.85,
            g_ldr: 0.0,
            mem_charge: 0.0,
            strike_env: 0.0,
            last_strike: 0.0,
            led_brightness: 0.0,
            svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.g_ldr = 0.0;
        self.mem_charge = 0.0;
        self.strike_env = 0.0;
        self.last_strike = 0.0;
        self.led_brightness = 0.0;
        self.svf.clear();
    }

    #[inline]
    fn step(&mut self, in_audio: [f32; 2], level_cv: f32, strike_trig: f32, sr: f32) -> [f32; 2] {
        if strike_trig >= 2.5 && self.last_strike < 2.5 {
            self.strike_env = 1.0;
        }
        self.last_strike = strike_trig;

        // Strike LED capacitor decays in ~4.5 ms
        let strike_decay = exp(-1.0 / (0.0045 * sr));
        self.strike_env *= strike_decay;

        let led_drive = clamp((level_cv * 0.1) + self.offset + self.strike_env, 0.0, 1.0);
        self.led_brightness = led_drive.max(self.g_ldr * 0.85);

        // Nonlinear optocoupler LDR resistance / conductance differential equation:
        // Fast LED flash charge (~1.2ms) for snappy West-Coast strike transients;
        // slow memory-dependent dark recovery (80ms..1500ms).
        let tau_rise = 0.0012;
        let base_fall_s = 0.08 + self.damping * 1.42; // 80ms .. 1500ms
        let mem_tau = base_fall_s * 1.6;

        // Memory tracks peak illumination slowly so bright transients leave a longer afterglow tail
        if led_drive > self.mem_charge {
            let alpha_m = 1.0 - exp(-1.0 / (0.012 * sr));
            self.mem_charge += (led_drive - self.mem_charge) * alpha_m;
        } else {
            let alpha_m = 1.0 - exp(-1.0 / (mem_tau * sr));
            self.mem_charge += (led_drive - self.mem_charge) * alpha_m;
        }

        if led_drive > self.g_ldr {
            let alpha_r = 1.0 - exp(-1.0 / (tau_rise * sr));
            self.g_ldr += (led_drive - self.g_ldr) * alpha_r;
        } else {
            // Effective dark-recovery time stretches when mem_charge is high & conductance drops
            let effective_fall = base_fall_s * (0.35 + 0.95 * self.mem_charge + 0.35 * (1.0 - self.g_ldr));
            let alpha_f = 1.0 - exp(-1.0 / (effective_fall.max(0.02) * sr));
            self.g_ldr += (led_drive - self.g_ldr) * alpha_f;
        }
        let g = self.g_ldr.clamp(0.0, 1.0);

        let vca_gain = match self.mode {
            0 => 1.0, // Pure Lowpass mode
            _ => powf(g, 1.25),
        };

        let mono_in = 0.5 * (in_audio[0] + in_audio[1]);
        let filtered_mono = match self.mode {
            1 => mono_in, // Pure VCA mode
            _ => {
                let fc = (24.0 * exp2(g * 9.5)).clamp(20.0, sr * 0.43);
                self.svf.process(mono_in, fc, self.resonance, SvfMode::Lp12, sr)
            }
        };

        // Preserve stereo width in VCA-only mode; soft-saturate vactrol output
        if self.mode == 1 {
            [soft_clip(in_audio[0] * vca_gain), soft_clip(in_audio[1] * vca_gain)]
        } else {
            let side = 0.5 * (in_audio[0] - in_audio[1]) * g;
            [
                soft_clip((filtered_mono + side) * vca_gain),
                soft_clip((filtered_mono - side) * vca_gain),
            ]
        }
    }
}

pub struct DualVactrolLpg {
    ch: [VactrolChannelState; 2],
}

impl Default for DualVactrolLpg {
    fn default() -> Self {
        Self::new()
    }
}

impl DualVactrolLpg {
    pub fn new() -> Self {
        Self {
            ch: [VactrolChannelState::new(), VactrolChannelState::new()],
        }
    }
}

const LPG_INPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "Ch1 Audio In", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Ch1 Level/CV", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Ch1 Strike Trig", kind: PortKind::Gate },
    PortDesc { id: 3, name: "Ch2 Audio In", kind: PortKind::Audio },
    PortDesc { id: 4, name: "Ch2 Level/CV", kind: PortKind::ModCv },
    PortDesc { id: 5, name: "Ch2 Strike Trig", kind: PortKind::Gate },
];

const LPG_OUTPUTS: [PortDesc; 2] = [
    PortDesc { id: 0, name: "Ch1 Audio Out", kind: PortKind::Audio },
    PortDesc { id: 1, name: "Ch2 Audio Out", kind: PortKind::Audio },
];

impl Module for DualVactrolLpg {
    fn kind(&self) -> ModuleKind {
        ModuleKind::DualVactrolLpg
    }

    fn inputs(&self) -> &[PortDesc] {
        &LPG_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &LPG_OUTPUTS
    }

    fn param_count(&self) -> usize {
        8
    }

    fn get_param(&self, index: usize) -> f32 {
        let c = index / 4;
        if c >= 2 {
            return 0.0;
        }
        match index % 4 {
            0 => self.ch[c].mode as f32,
            1 => self.ch[c].offset,
            2 => self.ch[c].damping,
            3 => self.ch[c].resonance,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        let c = index / 4;
        if c >= 2 {
            return;
        }
        match index % 4 {
            0 => self.ch[c].mode = value.clamp(0.0, 2.0) as u8,
            1 => self.ch[c].offset = value.clamp(0.0, 1.0),
            2 => self.ch[c].damping = value.clamp(0.0, 1.0),
            3 => self.ch[c].resonance = value.clamp(0.5, 4.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.ch[0].reset();
        self.ch[1].reset();
    }

    fn telemetry_led(&self) -> Option<f32> {
        Some(self.ch[0].led_brightness.max(self.ch[1].led_brightness).clamp(0.0, 1.0))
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
            let a1 = if !inputs.is_empty() { inputs[0].get_audio(f) } else { [0.0, 0.0] };
            let cv1 = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let st1 = if inputs.len() > 2 { inputs[2].get_cv(0, f) } else { 0.0 };

            let a2 = if inputs.len() > 3 { inputs[3].get_audio(f) } else { [0.0, 0.0] };
            let cv2 = if inputs.len() > 4 { inputs[4].get_cv(0, f) } else { 0.0 };
            let st2 = if inputs.len() > 5 { inputs[5].get_cv(0, f) } else { 0.0 };

            let out1 = self.ch[0].step(a1, cv1, st1, sr);
            let out2 = self.ch[1].step(a2, cv2, st2, sr);

            outputs[0].set_audio(f, out1);
            outputs[0].set_cv(0, f, out1[0] * 5.0);
            outputs[1].set_audio(f, out2);
            outputs[1].set_cv(0, f, out2[0] * 5.0);
        }
    }
}

// ============================================================================
// 21. DualSlopeGen — Dual Universal Slope Generator (DUSG)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlopePhase {
    Idle,
    Rising,
    Falling,
}

#[derive(Clone, Copy, Debug)]
struct SlopeChannel {
    rise_ms: f32,
    fall_ms: f32,
    curve: f32, // -1.0 (Log) .. 0.0 (Lin) .. +1.0 (Exp)
    cycle: bool,
    phase: SlopePhase,
    lin_pos: f32, // 0.0..1.0
    value: f32,   // 0.0..1.0 shaped output
    last_trig: f32,
    eor_samples: u16,
    eof_samples: u16,
}

impl SlopeChannel {
    const fn new() -> Self {
        Self {
            rise_ms: 15.0,
            fall_ms: 350.0,
            curve: 0.3,
            cycle: false,
            phase: SlopePhase::Idle,
            lin_pos: 0.0,
            value: 0.0,
            last_trig: 0.0,
            eor_samples: 0,
            eof_samples: 0,
        }
    }

    fn reset(&mut self) {
        self.phase = SlopePhase::Idle;
        self.lin_pos = 0.0;
        self.value = 0.0;
        self.last_trig = 0.0;
        self.eor_samples = 0;
        self.eof_samples = 0;
    }

    #[inline]
    fn shape_curve(u: f32, curve: f32) -> f32 {
        let t = u.clamp(0.0, 1.0);
        if abs(curve) < 0.01 {
            t
        } else if curve > 0.0 {
            // Exponential curve (snappier attack/decay)
            let p = 1.0 + curve * 2.5;
            powf(t, p)
        } else {
            // Logarithmic curve (punchy front, rounded knee)
            let p = 1.0 + (-curve) * 2.5;
            1.0 - powf(1.0 - t, p)
        }
    }

    #[inline]
    fn step(&mut self, trig: f32, signal_in: f32, exp_cv: f32, signal_connected: bool, sr: f32) -> (f32, f32, f32) {
        let trig_rose = trig >= 2.5 && self.last_trig < 2.5;
        self.last_trig = trig;

        // Exponential rate scaling: -5V..+5V scales time by 2^(-cv * 0.4)
        let rate_scale = exp2((exp_cv * 0.35).clamp(-4.0, 4.0));
        let rise_inc = (1000.0 / (self.rise_ms.max(0.2) * sr)) * rate_scale;
        let fall_inc = (1000.0 / (self.fall_ms.max(0.2) * sr)) * rate_scale;

        if trig_rose {
            self.phase = SlopePhase::Rising;
        } else if self.cycle && self.phase == SlopePhase::Idle {
            self.phase = SlopePhase::Rising;
        }

        let pulse_len = (0.0015 * sr) as u16; // 1.5ms EOR/EOF gate pulse

        if signal_connected && !self.cycle && self.phase == SlopePhase::Idle && !trig_rose {
            // Slew limiter mode on Signal In (normalized 0..10V)
            let target = (signal_in * 0.1).clamp(-1.0, 1.0);
            if target > self.value {
                self.value = (self.value + rise_inc).min(target);
            } else if target < self.value {
                self.value = (self.value - fall_inc).max(target);
            }
            self.lin_pos = self.value.clamp(0.0, 1.0);
        } else {
            match self.phase {
                SlopePhase::Idle => {
                    self.lin_pos = 0.0;
                    self.value = 0.0;
                }
                SlopePhase::Rising => {
                    self.lin_pos += rise_inc;
                    if self.lin_pos >= 1.0 {
                        self.lin_pos = 1.0;
                        self.value = 1.0;
                        self.phase = SlopePhase::Falling;
                        self.eor_samples = pulse_len;
                    } else {
                        self.value = Self::shape_curve(self.lin_pos, self.curve);
                    }
                }
                SlopePhase::Falling => {
                    // Hold at top if gate is still high and not cycling
                    if trig >= 2.5 && !self.cycle && !trig_rose {
                        self.lin_pos = 1.0;
                        self.value = 1.0;
                    } else {
                        self.lin_pos -= fall_inc;
                        if self.lin_pos <= 0.0 {
                            self.lin_pos = 0.0;
                            self.value = 0.0;
                            self.eof_samples = pulse_len;
                            self.phase = if self.cycle {
                                SlopePhase::Rising
                            } else {
                                SlopePhase::Idle
                            };
                        } else {
                            self.value = Self::shape_curve(self.lin_pos, self.curve);
                        }
                    }
                }
            }
        }

        let eor = if self.eor_samples > 0 {
            self.eor_samples -= 1;
            10.0
        } else {
            0.0
        };
        let eof = if self.eof_samples > 0 {
            self.eof_samples -= 1;
            10.0
        } else {
            0.0
        };

        (self.value * 10.0, eor, eof)
    }
}

pub struct DualSlopeGen {
    ch: [SlopeChannel; 2],
}

impl Default for DualSlopeGen {
    fn default() -> Self {
        Self::new()
    }
}

impl DualSlopeGen {
    pub const fn new() -> Self {
        Self {
            ch: [SlopeChannel::new(), SlopeChannel::new()],
        }
    }
}

const DUSG_INPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "A Trigger In", kind: PortKind::Gate },
    PortDesc { id: 1, name: "A Signal/Slew In", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "A Exp CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "B Trigger In", kind: PortKind::Gate },
    PortDesc { id: 4, name: "B Signal/Slew In", kind: PortKind::ModCv },
    PortDesc { id: 5, name: "B Exp CV", kind: PortKind::ModCv },
];

const DUSG_OUTPUTS: [PortDesc; 6] = [
    PortDesc { id: 0, name: "A Out (0..10V)", kind: PortKind::ModCv },
    PortDesc { id: 1, name: "A End Of Rise", kind: PortKind::Gate },
    PortDesc { id: 2, name: "A End Of Fall", kind: PortKind::Gate },
    PortDesc { id: 3, name: "B Out (0..10V)", kind: PortKind::ModCv },
    PortDesc { id: 4, name: "B End Of Rise", kind: PortKind::Gate },
    PortDesc { id: 5, name: "B End Of Fall", kind: PortKind::Gate },
];

impl Module for DualSlopeGen {
    fn kind(&self) -> ModuleKind {
        ModuleKind::DualSlopeGen
    }

    fn inputs(&self) -> &[PortDesc] {
        &DUSG_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &DUSG_OUTPUTS
    }

    fn param_count(&self) -> usize {
        8
    }

    fn get_param(&self, index: usize) -> f32 {
        let c = index / 4;
        if c >= 2 {
            return 0.0;
        }
        match index % 4 {
            0 => self.ch[c].rise_ms,
            1 => self.ch[c].fall_ms,
            2 => self.ch[c].curve,
            3 => if self.ch[c].cycle { 1.0 } else { 0.0 },
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        let c = index / 4;
        if c >= 2 {
            return;
        }
        match index % 4 {
            0 => self.ch[c].rise_ms = value.clamp(0.5, 10_000.0),
            1 => self.ch[c].fall_ms = value.clamp(0.5, 10_000.0),
            2 => self.ch[c].curve = value.clamp(-1.0, 1.0),
            3 => self.ch[c].cycle = value >= 0.5,
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.ch[0].reset();
        self.ch[1].reset();
    }

    fn telemetry_led(&self) -> Option<f32> {
        Some(self.ch[0].value.max(self.ch[1].value).clamp(0.0, 1.0))
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 6 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;

        // Detect if Signal/Slew inputs actually carry non-zero voltage in this block
        let sig_a_connected = inputs.len() > 1 && inputs[1].poly[0][..n].iter().any(|&v| abs(v) > 1e-4);
        let sig_b_connected = inputs.len() > 4 && inputs[4].poly[0][..n].iter().any(|&v| abs(v) > 1e-4);

        for f in 0..n {
            let ta = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let sa = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let ea = if inputs.len() > 2 { inputs[2].get_cv(0, f) } else { 0.0 };

            let tb = if inputs.len() > 3 { inputs[3].get_cv(0, f) } else { 0.0 };
            let sb = if inputs.len() > 4 { inputs[4].get_cv(0, f) } else { 0.0 };
            let eb = if inputs.len() > 5 { inputs[5].get_cv(0, f) } else { 0.0 };

            let (oa, eora, eofa) = self.ch[0].step(ta, sa, ea, sig_a_connected, sr);
            let (ob, eorb, eofb) = self.ch[1].step(tb, sb, eb, sig_b_connected, sr);

            outputs[0].set_cv(0, f, oa);
            outputs[1].set_cv(0, f, eora);
            outputs[2].set_cv(0, f, eofa);
            outputs[3].set_cv(0, f, ob);
            outputs[4].set_cv(0, f, eorb);
            outputs[5].set_cv(0, f, eofb);
        }
    }
}

// ============================================================================
// 22. SourceOfUncertainty — Fluctuating, Quantized, Stored Random & Noise
// ============================================================================

pub struct SourceOfUncertainty {
    bandwidth_hz: f32,
    quantized_n: u8, // 1..=12 -> N+1 states
    skew: f32,       // -1.0..+1.0
    level: f32,      // 0.0..1.0
    rng: u32,
    fluct_lp1: f32,
    fluct_lp2: f32,
    quantized_val: f32,
    stored_val: f32,
    last_clk: f32,
    pink_b0: f32,
    pink_b1: f32,
    pink_b2: f32,
}

impl Default for SourceOfUncertainty {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceOfUncertainty {
    pub const fn new() -> Self {
        Self {
            bandwidth_hz: 2.5,
            quantized_n: 5,
            skew: 0.0,
            level: 1.0,
            rng: 0x266A_BEEF,
            fluct_lp1: 0.0,
            fluct_lp2: 0.0,
            quantized_val: 2.5,
            stored_val: 0.0,
            last_clk: 0.0,
            pink_b0: 0.0,
            pink_b1: 0.0,
            pink_b2: 0.0,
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
    fn next_bipolar(&mut self) -> f32 {
        self.next_uni() * 2.0 - 1.0
    }
}

const SOU_INPUTS: [PortDesc; 3] = [
    PortDesc { id: 0, name: "Clock/Trig In", kind: PortKind::Gate },
    PortDesc { id: 1, name: "Bandwidth CV", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Skew CV", kind: PortKind::ModCv },
];

const SOU_OUTPUTS: [PortDesc; 5] = [
    PortDesc { id: 0, name: "Fluctuating Random", kind: PortKind::ModCv },
    PortDesc { id: 1, name: "Quantized Random", kind: PortKind::ModCv },
    PortDesc { id: 2, name: "Stored Random", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "White Noise", kind: PortKind::Audio },
    PortDesc { id: 4, name: "Pink Noise", kind: PortKind::Audio },
];

impl Module for SourceOfUncertainty {
    fn kind(&self) -> ModuleKind {
        ModuleKind::SourceOfUncertainty
    }

    fn inputs(&self) -> &[PortDesc] {
        &SOU_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &SOU_OUTPUTS
    }

    fn param_count(&self) -> usize {
        4
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.bandwidth_hz,
            1 => self.quantized_n as f32,
            2 => self.skew,
            3 => self.level,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.bandwidth_hz = value.clamp(0.1, 50.0),
            1 => self.quantized_n = value.clamp(1.0, 12.0) as u8,
            2 => self.skew = value.clamp(-1.0, 1.0),
            3 => self.level = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.fluct_lp1 = 0.0;
        self.fluct_lp2 = 0.0;
        self.quantized_val = 2.5;
        self.stored_val = 0.0;
        self.last_clk = 0.0;
        self.pink_b0 = 0.0;
        self.pink_b1 = 0.0;
        self.pink_b2 = 0.0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 5 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;

        for f in 0..n {
            let clk = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let bw_cv = if inputs.len() > 1 { inputs[1].get_cv(0, f) * 0.5 } else { 0.0 };
            let sk_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) * 0.1 } else { 0.0 };

            let white = self.next_bipolar();
            self.pink_b0 = 0.99886 * self.pink_b0 + white * 0.0555179;
            self.pink_b1 = 0.99332 * self.pink_b1 + white * 0.0750759;
            self.pink_b2 = 0.96900 * self.pink_b2 + white * 0.1538520;
            let pink = soft_clip((self.pink_b0 + self.pink_b1 + self.pink_b2 + white * 0.5362) * 0.4);

            // Band-limited 2-pole smooth fluctuating random
            let bw = (self.bandwidth_hz * exp2(bw_cv)).clamp(0.05, 80.0);
            let alpha = (1.0 - exp(-TWO_PI * bw / sr)).clamp(1e-5, 0.5);
            // Scale up input so RMS stays healthy after narrow lowpass filtering
            let gain_comp = (1.0 / alpha).sqrt().min(40.0);
            self.fluct_lp1 += (white * gain_comp - self.fluct_lp1) * alpha;
            self.fluct_lp2 += (self.fluct_lp1 - self.fluct_lp2) * alpha;
            let fluct_cv = soft_clip(self.fluct_lp2) * 5.0 * self.level;

            let skew = (self.skew + sk_cv).clamp(-1.0, 1.0);

            // Triggered Quantized (N+1 states) + Stored (skewed S&H)
            if clk >= 2.5 && self.last_clk < 2.5 {
                let u1 = self.next_uni();
                let u2 = self.next_uni();
                // Skew morphs between uniform and peaked/skewed distribution
                let shaped_u = if skew >= 0.0 {
                    let g = 0.5 * (u1 + u2);
                    u1 * (1.0 - skew) + powf(g, 0.6) * skew
                } else {
                    let s = -skew;
                    u1 * (1.0 - s) + (1.0 - powf(1.0 - u1, 1.8)) * s
                };

                let states = (self.quantized_n as usize).clamp(1, 12);
                let step_idx = ((shaped_u * (states as f32 + 0.999)) as usize).min(states);
                self.quantized_val = (step_idx as f32 / states as f32) * 10.0 * self.level;
                self.stored_val = ((shaped_u * 2.0 - 1.0) * 5.0) * self.level;
            }
            self.last_clk = clk;

            outputs[0].set_cv(0, f, fluct_cv);
            outputs[1].set_cv(0, f, self.quantized_val);
            outputs[2].set_cv(0, f, self.stored_val);
            outputs[3].set_audio_mono(f, white * self.level);
            outputs[4].set_audio_mono(f, pink * self.level);
        }
    }
}

// ============================================================================
// 23. TouchplateSequencer — Kinesthetic Touchplate Sequencer (8/16-Stage)
// ============================================================================

pub struct TouchplateSequencer {
    stages: u8,       // 2..=16
    glide_ms: f32,    // 0..=500ms
    pulse_width: f32, // 0.05..=0.95
    pitches_st: [f32; 16],
    pressures: [f32; 16], // 0..10V
    active_stage: usize,
    last_clk: f32,
    last_rst: f32,
    current_pitch_cv: f32,
    gate_samples_left: u32,
    stage_trig_left: u16,
    period_samples: u32,
    samples_since_clk: u32,
}

impl Default for TouchplateSequencer {
    fn default() -> Self {
        Self::new()
    }
}

impl TouchplateSequencer {
    pub const fn new() -> Self {
        Self {
            stages: 8,
            glide_ms: 15.0,
            pulse_width: 0.5,
            pitches_st: [
                0.0, 3.0, 7.0, 10.0, 12.0, 7.0, 5.0, 2.0,
                0.0, 5.0, 7.0, 12.0, 15.0, 10.0, 7.0, 3.0,
            ],
            pressures: [
                8.5, 6.0, 7.5, 5.5, 9.0, 6.5, 7.0, 5.0,
                8.0, 6.5, 7.5, 9.5, 7.0, 6.0, 8.0, 5.5,
            ],
            active_stage: 0,
            last_clk: 0.0,
            last_rst: 0.0,
            current_pitch_cv: 0.0,
            gate_samples_left: 0,
            stage_trig_left: 0,
            period_samples: 12_000,
            samples_since_clk: 0,
        }
    }
}

const TPS_INPUTS: [PortDesc; 3] = [
    PortDesc { id: 0, name: "Clock/Strobe In", kind: PortKind::Gate },
    PortDesc { id: 1, name: "Reset In", kind: PortKind::Gate },
    PortDesc { id: 2, name: "Stage Select CV", kind: PortKind::ModCv },
];

const TPS_OUTPUTS: [PortDesc; 4] = [
    PortDesc { id: 0, name: "Pitch CV (1V/oct)", kind: PortKind::PitchCv },
    PortDesc { id: 1, name: "Pulse Gate Out", kind: PortKind::Gate },
    PortDesc { id: 2, name: "Pressure CV", kind: PortKind::ModCv },
    PortDesc { id: 3, name: "Stage Trigger", kind: PortKind::Gate },
];

impl Module for TouchplateSequencer {
    fn kind(&self) -> ModuleKind {
        ModuleKind::TouchplateSequencer
    }

    fn inputs(&self) -> &[PortDesc] {
        &TPS_INPUTS
    }

    fn outputs(&self) -> &[PortDesc] {
        &TPS_OUTPUTS
    }

    fn param_count(&self) -> usize {
        35 // stages, glide, pulse_width, 16 pitches, 16 pressures
    }

    fn get_param(&self, index: usize) -> f32 {
        match index {
            0 => self.stages as f32,
            1 => self.glide_ms,
            2 => self.pulse_width,
            3..=18 => self.pitches_st[index - 3],
            19..=34 => self.pressures[index - 19],
            _ => 0.0,
        }
    }

    fn set_param(&mut self, index: usize, value: f32) {
        if !value.is_finite() {
            return;
        }
        match index {
            0 => self.stages = value.clamp(2.0, 16.0) as u8,
            1 => self.glide_ms = value.clamp(0.0, 500.0),
            2 => self.pulse_width = value.clamp(0.05, 0.95),
            3..=18 => self.pitches_st[index - 3] = value.clamp(-24.0, 24.0),
            19..=34 => self.pressures[index - 19] = value.clamp(0.0, 10.0),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.active_stage = 0;
        self.last_clk = 0.0;
        self.last_rst = 0.0;
        self.current_pitch_cv = self.pitches_st[0] / 12.0;
        self.gate_samples_left = 0;
        self.stage_trig_left = 0;
        self.samples_since_clk = 0;
    }

    fn process_block(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer]) {
        self.process_quantum(inputs, outputs, BLOCK_FRAMES);
    }

    fn process_quantum(&mut self, inputs: &[SignalBuffer], outputs: &mut [SignalBuffer], frames: usize) {
        if outputs.len() < 4 {
            return;
        }
        let n = frames.clamp(1, BLOCK_FRAMES);
        let sr = RATE as f32;
        let max_stages = (self.stages as usize).clamp(2, 16);
        let stage_sel_connected = inputs.len() > 2 && inputs[2].poly[0][..n].iter().any(|&v| abs(v) > 1e-4);

        let glide_alpha = if self.glide_ms <= 0.5 {
            1.0
        } else {
            1.0 - exp(-1.0 / (self.glide_ms * 0.001 * sr))
        };

        for f in 0..n {
            let clk = if !inputs.is_empty() { inputs[0].get_cv(0, f) } else { 0.0 };
            let rst = if inputs.len() > 1 { inputs[1].get_cv(0, f) } else { 0.0 };
            let sel_cv = if inputs.len() > 2 { inputs[2].get_cv(0, f) } else { 0.0 };

            self.samples_since_clk = self.samples_since_clk.saturating_add(1);

            if rst >= 2.5 && self.last_rst < 2.5 {
                self.active_stage = 0;
            }
            self.last_rst = rst;

            if stage_sel_connected {
                let norm = (sel_cv * 0.1).clamp(0.0, 0.9999);
                let target_stage = (norm * max_stages as f32) as usize;
                if target_stage != self.active_stage {
                    self.active_stage = target_stage;
                    self.stage_trig_left = (0.0015 * sr) as u16;
                    self.gate_samples_left = ((self.period_samples as f32 * self.pulse_width) as u32).max(64);
                }
            }

            if clk >= 2.5 && self.last_clk < 2.5 {
                if self.samples_since_clk > 64 {
                    self.period_samples = self.samples_since_clk.min(RATE * 4);
                }
                self.samples_since_clk = 0;
                if !stage_sel_connected {
                    self.active_stage = (self.active_stage + 1) % max_stages;
                }
                self.stage_trig_left = (0.0015 * sr) as u16;
                self.gate_samples_left = ((self.period_samples as f32 * self.pulse_width) as u32).max(64);
            }
            self.last_clk = clk;

            let target_pitch = self.pitches_st[self.active_stage] / 12.0;
            self.current_pitch_cv += (target_pitch - self.current_pitch_cv) * glide_alpha;
            let pressure = self.pressures[self.active_stage];

            let pulse_gate = if self.gate_samples_left > 0 {
                self.gate_samples_left -= 1;
                10.0
            } else {
                0.0
            };

            let stage_trig = if self.stage_trig_left > 0 {
                self.stage_trig_left -= 1;
                10.0
            } else {
                0.0
            };

            outputs[0].set_cv(0, f, self.current_pitch_cv);
            outputs[1].set_cv(0, f, pulse_gate);
            outputs[2].set_cv(0, f, pressure);
            outputs[3].set_cv(0, f, stage_trig);
        }
    }
}
