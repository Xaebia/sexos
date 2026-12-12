//! VOLKER Modular Signal Chain & Virtual Rig / Channel Strip Engine.
//!
//! Combines all 11 zero-dependency pure-Rust processors into a single reorderable,
//! zero-allocation real-time signal chain with bypassed slots costing zero CPU.

use crate::analog::{NoiseGate, PedalDrive, TubeAmp};
use crate::dsp::{db_to_lin, Biquad, BiquadKind, SafetyLimiter};
pub use crate::dsp::SyncDivision;
use crate::dynamics::StudioCompressor;
use crate::effect::VoltEffect;
use crate::eq::DynamicEq;
use crate::ir::{CabIrProcessor, IrInfo};
use crate::modfx::{BbdFlanger, ModRack};
use crate::neural::{ModelInfo, NeuralAmpProcessor};
pub use crate::presets_bank::{
    NativePreset, LEGACY_PRESET_COUNT, NATIVE_PRESETS, NATIVE_PRESET_COUNT, PRESET_NAMES,
};
use crate::space::{StudioReverb, TapeEcho};
use crate::telemetry::VoltTelemetry;
use crate::wear::AnalogWear;

pub const NUM_SLOTS: usize = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum SlotId {
    NoiseGate = 0,
    PedalDrive = 1,
    TubeAmp = 2,
    NeuralAmp = 3,
    CabIr = 4,
    Compressor = 5,
    DynamicEq = 6,
    BbdFlanger = 7,
    ModRack = 8,
    TapeEcho = 9,
    Reverb = 10,
}

impl SlotId {
    pub fn from_usize(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::NoiseGate),
            1 => Some(Self::PedalDrive),
            2 => Some(Self::TubeAmp),
            3 => Some(Self::NeuralAmp),
            4 => Some(Self::CabIr),
            5 => Some(Self::Compressor),
            6 => Some(Self::DynamicEq),
            7 => Some(Self::BbdFlanger),
            8 => Some(Self::ModRack),
            9 => Some(Self::TapeEcho),
            10 => Some(Self::Reverb),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::NoiseGate => "Noise Gate",
            Self::PedalDrive => "WDF Drive / Fuzz",
            Self::TubeAmp => "12AX7 Tube Amp",
            Self::NeuralAmp => "Neural Amp (NAM/AIDA-X)",
            Self::CabIr => "Cab IR Convolver",
            Self::Compressor => "VM-COMP Dynamics",
            Self::DynamicEq => "Pro-Q Dynamic EQ",
            Self::BbdFlanger => "512-Stage BBD Flanger",
            Self::ModRack => "Mod Rack (Chorus/Phaser/Wah/Trem)",
            Self::TapeEcho => "RE-201 Tape Echo",
            Self::Reverb => "FDN Studio Reverb",
        }
    }
}

// PRESET_NAMES is re-exported from `crate::presets_bank` (227 native presets).

pub struct VolkerChain {
    pub gate: NoiseGate,
    pub drive: PedalDrive,
    pub tube_amp: TubeAmp,
    pub neural_amp: NeuralAmpProcessor,
    pub cab_ir: CabIrProcessor,
    pub comp: StudioCompressor,
    pub eq: DynamicEq,
    pub flanger: BbdFlanger,
    pub mod_rack: ModRack,
    pub tape_echo: TapeEcho,
    pub reverb: StudioReverb,
    pub wear: AnalogWear,
    pub telemetry: VoltTelemetry,

    /// Active signal-flow routing order (reorderable at runtime!).
    pub order: [SlotId; NUM_SLOTS],
    pub master_gain_norm: f32,
    parallel_dry_mix: f32,
    dual_amp_blend: f32,
    split_low_hz: f32,
    host_bpm: f32,
    echo_sync: SyncDivision,
    mod_sync: SyncDivision,
    split_lp1_l: Biquad,
    split_lp2_l: Biquad,
    split_lp1_r: Biquad,
    split_lp2_r: Biquad,
    split_hp1_l: Biquad,
    split_hp2_l: Biquad,
    split_hp1_r: Biquad,
    split_hp2_r: Biquad,
    limiter: SafetyLimiter,
    sample_rate: f32,
    scratch_in_l: Vec<f32>,
    scratch_in_r: Vec<f32>,
    scratch_low_l: Vec<f32>,
    scratch_low_r: Vec<f32>,
    scratch_amp_l: Vec<f32>,
    scratch_amp_r: Vec<f32>,
}

impl Default for VolkerChain {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl VolkerChain {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut chain = Self {
            gate: NoiseGate::new(sr),
            drive: PedalDrive::new(sr),
            tube_amp: TubeAmp::new(sr),
            neural_amp: NeuralAmpProcessor::new(sr),
            cab_ir: CabIrProcessor::new(sr),
            comp: StudioCompressor::new(sr),
            eq: DynamicEq::new(sr),
            flanger: BbdFlanger::new(sr),
            mod_rack: ModRack::new(sr),
            tape_echo: TapeEcho::new(sr),
            reverb: StudioReverb::new(sr),
            wear: AnalogWear::new(sr),
            telemetry: VoltTelemetry::new(),
            order: [
                SlotId::NoiseGate,
                SlotId::PedalDrive,
                SlotId::TubeAmp,
                SlotId::NeuralAmp,
                SlotId::CabIr,
                SlotId::Compressor,
                SlotId::DynamicEq,
                SlotId::BbdFlanger,
                SlotId::ModRack,
                SlotId::TapeEcho,
                SlotId::Reverb,
            ],
            master_gain_norm: 0.5,
            parallel_dry_mix: 0.0,
            dual_amp_blend: 0.0,
            split_low_hz: 0.0,
            host_bpm: 120.0,
            echo_sync: SyncDivision::Free,
            mod_sync: SyncDivision::Free,
            split_lp1_l: Biquad::bypass(),
            split_lp2_l: Biquad::bypass(),
            split_lp1_r: Biquad::bypass(),
            split_lp2_r: Biquad::bypass(),
            split_hp1_l: Biquad::bypass(),
            split_hp2_l: Biquad::bypass(),
            split_hp1_r: Biquad::bypass(),
            split_hp2_r: Biquad::bypass(),
            limiter: SafetyLimiter::new(sr),
            sample_rate: sr,
            scratch_in_l: vec![0.0; 2048],
            scratch_in_r: vec![0.0; 2048],
            scratch_low_l: vec![0.0; 2048],
            scratch_low_r: vec![0.0; 2048],
            scratch_amp_l: vec![0.0; 2048],
            scratch_amp_r: vec![0.0; 2048],
        };
        chain.load_preset(0);
        chain.refresh_curves();
        chain
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.sample_rate = sr;
        self.gate.set_sample_rate(sr);
        self.drive.set_sample_rate(sr);
        self.tube_amp.set_sample_rate(sr);
        self.neural_amp.set_sample_rate(sr);
        self.cab_ir.set_sample_rate(sr);
        self.comp.set_sample_rate(sr);
        self.eq.set_sample_rate(sr);
        self.flanger.set_sample_rate(sr);
        self.mod_rack.set_sample_rate(sr);
        self.tape_echo.set_sample_rate(sr);
        self.reverb.set_sample_rate(sr);
        self.wear.set_sample_rate(sr);
        self.limiter.set_sample_rate(sr);
        if self.split_low_hz > 0.0 {
            self.split_low_hz = self.split_low_hz.clamp(20.0, sr * 0.45);
            self.update_split_filters();
        }
        self.refresh_curves();
    }

    pub fn reset(&mut self) {
        self.gate.reset();
        self.drive.reset();
        self.tube_amp.reset();
        self.neural_amp.reset();
        self.cab_ir.reset();
        self.comp.reset();
        self.eq.reset();
        self.flanger.reset();
        self.mod_rack.reset();
        self.tape_echo.reset();
        self.reverb.reset();
        self.wear.reset();
        self.limiter.reset();
        self.reset_split_filters();
    }

    /// Reorder two positions in the signal chain.
    pub fn move_slot(&mut self, from_pos: usize, to_pos: usize) {
        if from_pos >= NUM_SLOTS || to_pos >= NUM_SLOTS || from_pos == to_pos {
            return;
        }
        let item = self.order[from_pos];
        if from_pos < to_pos {
            for i in from_pos..to_pos {
                self.order[i] = self.order[i + 1];
            }
        } else {
            for i in (to_pos + 1..=from_pos).rev() {
                self.order[i] = self.order[i - 1];
            }
        }
        self.order[to_pos] = item;
    }

    pub fn set_slot_bypass(&mut self, slot: usize, bypassed: bool) {
        match SlotId::from_usize(slot) {
            Some(SlotId::NoiseGate) => self.gate.set_bypassed(bypassed),
            Some(SlotId::PedalDrive) => self.drive.set_bypassed(bypassed),
            Some(SlotId::TubeAmp) => self.tube_amp.set_bypassed(bypassed),
            Some(SlotId::NeuralAmp) => self.neural_amp.set_bypassed(bypassed),
            Some(SlotId::CabIr) => self.cab_ir.set_bypassed(bypassed),
            Some(SlotId::Compressor) => self.comp.set_bypassed(bypassed),
            Some(SlotId::DynamicEq) => self.eq.set_bypassed(bypassed),
            Some(SlotId::BbdFlanger) => self.flanger.set_bypassed(bypassed),
            Some(SlotId::ModRack) => self.mod_rack.set_bypassed(bypassed),
            Some(SlotId::TapeEcho) => self.tape_echo.set_bypassed(bypassed),
            Some(SlotId::Reverb) => self.reverb.set_bypassed(bypassed),
            None => {}
        }
    }

    pub fn is_slot_bypassed(&self, slot: usize) -> bool {
        match SlotId::from_usize(slot) {
            Some(SlotId::NoiseGate) => self.gate.bypassed(),
            Some(SlotId::PedalDrive) => self.drive.bypassed(),
            Some(SlotId::TubeAmp) => self.tube_amp.bypassed(),
            Some(SlotId::NeuralAmp) => self.neural_amp.bypassed(),
            Some(SlotId::CabIr) => self.cab_ir.bypassed(),
            Some(SlotId::Compressor) => self.comp.bypassed(),
            Some(SlotId::DynamicEq) => self.eq.bypassed(),
            Some(SlotId::BbdFlanger) => self.flanger.bypassed(),
            Some(SlotId::ModRack) => self.mod_rack.bypassed(),
            Some(SlotId::TapeEcho) => self.tape_echo.bypassed(),
            Some(SlotId::Reverb) => self.reverb.bypassed(),
            None => true,
        }
    }

    /// Set a parameter by `(slot, param_idx)` matching the WASM / Studio UI contract.
    pub fn set_slot_param(&mut self, slot: usize, param_idx: usize, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match slot {
            0 => {
                let id = match param_idx {
                    0 => "threshold",
                    1 => "attack",
                    2 => "release",
                    3 => "range",
                    4 => "hold",
                    _ => return false,
                };
                self.gate.set_control(id, v)
            }
            1 => {
                let id = match param_idx {
                    0 => "mode",
                    1 => "drive",
                    2 => "tone",
                    3 => "level",
                    4 => "mix",
                    _ => return false,
                };
                self.drive.set_control(id, v)
            }
            2 => {
                let id = match param_idx {
                    0 => "voicing",
                    1 => "gain",
                    2 => "bass",
                    3 => "mid",
                    4 => "treble",
                    5 => "presence",
                    6 => "sag",
                    7 => "master",
                    _ => return false,
                };
                self.tube_amp.set_control(id, v)
            }
            3 => {
                let id = match param_idx {
                    0 => "model",
                    1 => "input_gain",
                    2 => "output_gain",
                    3 => "bass",
                    4 => "mid",
                    5 => "treble",
                    6 => "calibrate",
                    7 => "mix",
                    _ => return false,
                };
                self.neural_amp.set_control(id, v)
            }
            4 => {
                let id = match param_idx {
                    0 => "cab_select",
                    1 => "mic_pos",
                    2 => "low_cut",
                    3 => "high_cut",
                    4 => "room",
                    5 => "mix",
                    _ => return false,
                };
                self.cab_ir.set_control(id, v)
            }
            5 => {
                let id = match param_idx {
                    0 => "mode",
                    1 => "threshold",
                    2 => "ratio",
                    3 => "attack",
                    4 => "release",
                    5 => "input_drive",
                    6 => "makeup",
                    7 => "mix",
                    8 => "hi_ratio",
                    9 => "link",
                    10 => "sc_hpf",
                    11 => "sc_mid_freq",
                    12 => "sc_mid_gain",
                    _ => return false,
                };
                let ok = self.comp.set_control(id, v);
                if param_idx >= 10 {
                    self.comp.fill_sidechain_curve(&mut self.telemetry.sc_curve_db);
                }
                ok
            }
            6 => {
                let ok = match param_idx {
                    0 => self.eq.set_control("voicing", v),
                    1 => self.eq.set_control("ms_mode", v),
                    2 => self.eq.set_control("output_gain", v),
                    idx if idx >= 3 => {
                        let rel = idx - 3;
                        let band = rel / 8;
                        let field = match rel % 8 {
                            0 => "on",
                            1 => "type",
                            2 => "freq",
                            3 => "gain",
                            4 => "q",
                            5 => "dyn",
                            6 => "thresh",
                            7 => "place",
                            _ => return false,
                        };
                        self.eq.set_band_param(band, field, v)
                    }
                    _ => false,
                };
                if ok {
                    self.eq.fill_response_curve(&mut self.telemetry.eq_curve_db);
                }
                ok
            }
            7 => {
                let id = match param_idx {
                    0 => "rate",
                    1 => "depth",
                    2 => "manual",
                    3 => "feedback",
                    4 => "tzf",
                    5 => "stereo_width",
                    6 => "env_follow",
                    7 => "mix",
                    8 => "grit",
                    _ => return false,
                };
                self.flanger.set_control(id, v)
            }
            8 => {
                let id = match param_idx {
                    0 => "mode",
                    1 => "rate",
                    2 => "depth",
                    3 => "feedback",
                    4 => "tone",
                    5 => "stereo",
                    6 => "mix",
                    _ => return false,
                };
                self.mod_rack.set_control(id, v)
            }
            9 => {
                let id = match param_idx {
                    0 => "heads",
                    1 => "time",
                    2 => "feedback",
                    3 => "wow_flutter",
                    4 => "tape_sat",
                    5 => "tone",
                    6 => "ping_pong",
                    7 => "mix",
                    _ => return false,
                };
                self.tape_echo.set_control(id, v)
            }
            10 => {
                let id = match param_idx {
                    0 => "mode",
                    1 => "decay",
                    2 => "predelay",
                    3 => "damping",
                    4 => "size",
                    5 => "mod_depth",
                    6 => "mix",
                    _ => return false,
                };
                self.reverb.set_control(id, v)
            }
            11 => match param_idx {
                0 => {
                    self.wear.set_global(v);
                    true
                }
                1 => {
                    self.master_gain_norm = v;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }

    pub fn load_neural_model_json(&mut self, json: &str) -> Result<ModelInfo, String> {
        let info = self.neural_amp.load_model_json(json)?;
        self.neural_amp.set_bypassed(false);
        self.tube_amp.set_bypassed(true);
        Ok(info)
    }

    pub fn load_cab_ir_wav(&mut self, bytes: &[u8]) -> Result<IrInfo, String> {
        let info = self.cab_ir.load_wav_bytes(bytes)?;
        self.cab_ir.set_bypassed(false);
        Ok(info)
    }

    pub fn load_cab_true_stereo_ir(
        &mut self,
        ll: &[f32],
        lr: &[f32],
        rl: &[f32],
        rr: &[f32],
        src_sr: f32,
    ) -> IrInfo {
        let info = self.cab_ir.load_true_stereo_ir(ll, lr, rl, rr, src_sr);
        self.cab_ir.set_bypassed(false);
        info
    }

    /// Load a secondary stereo cabinet IR (Slot B) for phase-aligned dual-IR blending.
    pub fn load_cab_ir_b(&mut self, ir_l: &[f32], ir_r: &[f32], src_sr: f32) -> IrInfo {
        let info = self.cab_ir.load_secondary_ir(ir_l, ir_r, src_sr);
        self.cab_ir.set_bypassed(false);
        info
    }

    /// Set dual-IR cabinet blend (`0.0` = 100% IR A, `1.0` = 100% IR B, `0.5` = 50/50 blend).
    #[inline]
    pub fn set_cab_ir_blend(&mut self, blend: f32) {
        self.cab_ir.set_ir_blend(blend);
    }

    /// Current dual-IR cabinet blend (`0.0..=1.0`).
    #[inline]
    pub fn cab_ir_blend(&self) -> f32 {
        self.cab_ir.ir_blend()
    }

    /// Set parallel dry/wet mix (`0.0` = 100% wet serial chain, `1.0` = 100% dry input).
    #[inline]
    pub fn set_parallel_dry_mix(&mut self, mix: f32) {
        self.parallel_dry_mix = if mix.is_finite() {
            mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Current parallel dry mix (`0.0..=1.0`).
    #[inline]
    pub fn parallel_dry_mix(&self) -> f32 {
        self.parallel_dry_mix
    }

    /// Configure zero-alloc LR4 frequency-split routing: audio below `hz` bypasses the
    /// pedal/amp/cab chain clean & tight while audio above `hz` runs through the full chain.
    /// Pass `0.0` (or `<= 0.0`) to disable frequency-split routing.
    pub fn set_split_low_hz(&mut self, hz: f32) {
        if !hz.is_finite() || hz <= 0.0 {
            self.split_low_hz = 0.0;
            self.reset_split_filters();
        } else {
            self.split_low_hz = hz.clamp(20.0, self.sample_rate * 0.45);
            self.update_split_filters();
        }
    }

    /// Active low-band crossover frequency in Hz (`0.0` when disabled).
    #[inline]
    pub fn split_low_hz(&self) -> f32 {
        self.split_low_hz
    }

    /// Store host DAW tempo in BPM (clamped to `20.0..=300.0`) and dynamically update
    /// tempo-synced Tape Echo delay time and BBD Flanger / ModRack LFO rates. Zero allocations.
    #[inline]
    pub fn set_host_bpm(&mut self, bpm: f32) {
        if bpm.is_finite() && bpm > 0.0 {
            self.host_bpm = bpm.clamp(20.0, 300.0);
            self.apply_tempo_sync();
        }
    }

    /// Current host DAW tempo in BPM.
    #[inline]
    pub fn host_bpm(&self) -> f32 {
        self.host_bpm
    }

    /// Set host-BPM tempo sync division for [`TapeEcho`]. When `div != SyncDivision::Free`,
    /// delay time is automatically locked to `60_000.0 / bpm * div.beats_multiplier()` ms
    /// with zero heap allocations.
    #[inline]
    pub fn set_echo_sync(&mut self, div: SyncDivision) {
        self.echo_sync = div;
        self.apply_tempo_sync();
    }

    /// Current [`TapeEcho`] tempo sync division.
    #[inline]
    pub fn echo_sync(&self) -> SyncDivision {
        self.echo_sync
    }

    /// Set host-BPM tempo sync division for [`BbdFlanger`] and [`ModRack`]. When
    /// `div != SyncDivision::Free`, LFO rate is automatically locked to
    /// `bpm / (60.0 * div.beats_multiplier() * 4.0)` Hz with zero heap allocations.
    #[inline]
    pub fn set_mod_sync(&mut self, div: SyncDivision) {
        self.mod_sync = div;
        self.apply_tempo_sync();
    }

    /// Current [`BbdFlanger`] / [`ModRack`] tempo sync division.
    #[inline]
    pub fn mod_sync(&self) -> SyncDivision {
        self.mod_sync
    }

    #[inline]
    fn apply_tempo_sync(&mut self) {
        if self.echo_sync == SyncDivision::Free {
            self.tape_echo.set_synced_time_ms(None);
        } else {
            let ms = 60_000.0 / self.host_bpm * self.echo_sync.beats_multiplier();
            self.tape_echo.set_synced_time_ms(Some(ms));
        }
        if self.mod_sync == SyncDivision::Free {
            self.flanger.set_synced_rate_hz(None);
            self.mod_rack.set_synced_rate_hz(None);
        } else {
            let hz = self.host_bpm / (60.0 * self.mod_sync.beats_multiplier() * 4.0);
            self.flanger.set_synced_rate_hz(Some(hz));
            self.mod_rack.set_synced_rate_hz(Some(hz));
        }
    }

    fn update_split_filters(&mut self) {
        // LR4 crossover: two cascaded 2nd-order Butterworth filters (Q = 1 / sqrt(2))
        // give 24 dB/oct rolloff and flat, in-phase 0 dB summation across the crossover.
        const Q_BUTTERWORTH: f32 = core::f32::consts::FRAC_1_SQRT_2;
        let hz = self.split_low_hz;
        let sr = self.sample_rate;
        self.split_lp1_l.set_params(BiquadKind::LowPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_lp2_l.set_params(BiquadKind::LowPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_lp1_r.set_params(BiquadKind::LowPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_lp2_r.set_params(BiquadKind::LowPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_hp1_l.set_params(BiquadKind::HighPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_hp2_l.set_params(BiquadKind::HighPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_hp1_r.set_params(BiquadKind::HighPass, hz, Q_BUTTERWORTH, 0.0, sr);
        self.split_hp2_r.set_params(BiquadKind::HighPass, hz, Q_BUTTERWORTH, 0.0, sr);
    }

    fn reset_split_filters(&mut self) {
        self.split_lp1_l.reset();
        self.split_lp2_l.reset();
        self.split_lp1_r.reset();
        self.split_lp2_r.reset();
        self.split_hp1_l.reset();
        self.split_hp2_l.reset();
        self.split_hp1_r.reset();
        self.split_hp2_r.reset();
    }

    /// Total number of built-in native presets (legacy factory + studio rigs + artist rigs).
    #[inline]
    pub const fn preset_count() -> usize {
        PRESET_NAMES.len()
    }

    /// Name of the native preset at `idx` (wraps modulo [`Self::preset_count`]).
    #[inline]
    pub fn preset_name(idx: usize) -> &'static str {
        PRESET_NAMES[idx % PRESET_NAMES.len()]
    }

    pub fn refresh_curves(&mut self) {
        self.eq.fill_response_curve(&mut self.telemetry.eq_curve_db);
        self.comp.fill_sidechain_curve(&mut self.telemetry.sc_curve_db);
    }

    /// 1-click Reference Match EQ: configures the 8-band `DynamicEq` to match
    /// `source_db` toward `target_db` (level-normalized) at `strength` (`0.0..=1.0`),
    /// enables the EQ slot automatically, and refreshes the EQ telemetry curve.
    pub fn match_eq_to_profile(
        &mut self,
        source_db: &[f32; 8],
        target_db: &[f32; 8],
        strength: f32,
    ) {
        self.eq
            .match_spectral_profile(source_db, target_db, strength);
        self.set_slot_bypass(SlotId::DynamicEq as usize, false);
        self.eq.fill_response_curve(&mut self.telemetry.eq_curve_db);
    }

    /// Load any built-in native preset (`0..VolkerChain::preset_count()`).
    /// Zero heap allocations — safe to call on the audio thread.
    pub fn load_preset(&mut self, idx: usize) {
        // Bypass everything first for clean preset recall
        for s in 0..NUM_SLOTS {
            self.set_slot_bypass(s, true);
        }
        self.wear.set_global(0.0);
        self.master_gain_norm = 0.5;
        self.parallel_dry_mix = 0.0;
        self.set_split_low_hz(0.0);
        self.echo_sync = SyncDivision::Free;
        self.mod_sync = SyncDivision::Free;
        self.apply_tempo_sync();

        let p_idx = idx % Self::preset_count();
        if p_idx >= LEGACY_PRESET_COUNT {
            let preset = &NATIVE_PRESETS[p_idx - LEGACY_PRESET_COUNT];
            for s in 0..NUM_SLOTS {
                if (preset.active_slots_mask & (1u16 << s)) != 0 {
                    self.set_slot_bypass(s, false);
                }
            }
            for &(slot, param_idx, val) in preset.params() {
                self.set_slot_param(slot as usize, param_idx as usize, val);
            }
            self.wear.set_global(preset.wear);
            self.master_gain_norm = preset.master;
            self.refresh_curves();
            return;
        }

        match p_idx {
            0 => {
                // Modern Metal NAM Rig: Gate -> WDF OD -> Neural High-Gain -> 4x12 V30 Cab -> Pro-Q -> Reverb
                self.gate.set_bypassed(false);
                self.gate.set_control("threshold", 0.35);
                self.drive.set_bypassed(false);
                self.drive.set_control("mode", 0.33); // Tube Screamer boost
                self.drive.set_control("drive", 0.25);
                self.drive.set_control("tone", 0.65);
                self.drive.set_control("level", 0.72);
                self.neural_amp.set_bypassed(false);
                self.neural_amp.set_control("model", 0.60); // Modern High-Gain
                self.neural_amp.set_control("input_gain", 0.58);
                self.cab_ir.set_bypassed(false);
                self.cab_ir.set_control("cab_select", 0.42); // 4x12 V30
                self.cab_ir.set_control("mic_pos", 0.40);
                self.eq.set_bypassed(false);
                self.eq.set_band_param(0, "on", 1.0);
                self.eq.set_band_param(0, "type", 0.6); // LowCut
                self.eq.set_band_param(0, "freq", 0.18);
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mode", 0.0);
                self.reverb.set_control("mix", 0.14);
            }
            1 => {
                // Vintage Tweed Blues: WDF Silicon OD -> Tube Amp Tweed -> 1x12 Tweed -> Spring Reverb
                self.drive.set_bypassed(false);
                self.drive.set_control("mode", 0.0);
                self.drive.set_control("drive", 0.45);
                self.tube_amp.set_bypassed(false);
                self.tube_amp.set_control("voicing", 0.25); // Tweed Deluxe
                self.tube_amp.set_control("gain", 0.58);
                self.tube_amp.set_control("sag", 0.65);
                self.cab_ir.set_bypassed(false);
                self.cab_ir.set_control("cab_select", 0.0); // 1x12 Tweed
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mode", 0.66); // Spring-636
                self.reverb.set_control("mix", 0.28);
                self.wear.set_global(0.22);
            }
            2 => {
                // Pulsar VM-COMP Bus Glue: VM-COMP Vari-Mu + subtle Pro-Q air shelf
                self.comp.set_bypassed(false);
                self.comp.set_control("mode", 0.0); // Vari-Mu
                self.comp.set_control("threshold", 0.52);
                self.comp.set_control("attack", 0.35);
                self.comp.set_control("release", 0.42);
                self.comp.set_control("input_drive", 0.58);
                self.comp.set_control("makeup", 0.42);
                self.comp.set_control("mix", 0.85);
                self.comp.set_control("sc_hpf", 0.28);
                self.comp.set_control("sc_mid_freq", 0.55);
                self.comp.set_control("sc_mid_gain", 0.62);
                self.eq.set_bypassed(false);
                self.eq.set_control("voicing", 0.5); // Pultec Tube
                self.wear.set_global(0.12);
            }
            3 => {
                // Pro-Q Mastering Polish: 8-band Dynamic EQ + Brickwall Limiter
                self.eq.set_bypassed(false);
                self.eq.set_control("voicing", 0.0);
                self.eq.set_band_param(1, "gain", 0.56);
                self.eq.set_band_param(3, "gain", 0.44);
                self.eq.set_band_param(3, "dyn", 0.32);
                self.eq.set_band_param(6, "gain", 0.58);
                self.comp.set_bypassed(false);
                self.comp.set_control("mode", 0.95); // Brickwall Limiter
                self.comp.set_control("threshold", 0.78);
                self.comp.set_control("makeup", 0.38);
            }
            4 => {
                // BL-20 80s BBD Flanger Dream: Neural Clean -> 2x12 Cab -> VCA Glue -> Bright Daft Punk / Talking Heads BBD Flanger -> Plate-140
                self.neural_amp.set_bypassed(false);
                self.neural_amp.set_control("model", 0.2); // Edge of Breakup
                self.neural_amp.set_control("input_gain", 0.50);
                self.neural_amp.set_control("output_gain", 0.58);
                self.neural_amp.set_control("bass", 0.48);
                self.neural_amp.set_control("mid", 0.54);
                self.neural_amp.set_control("treble", 0.66);
                self.cab_ir.set_bypassed(false);
                self.cab_ir.set_control("cab_select", 0.25); // 2x12 British Blue
                self.cab_ir.set_control("mic_pos", 0.35);
                self.cab_ir.set_control("low_cut", 0.16);
                self.cab_ir.set_control("high_cut", 0.86);
                self.cab_ir.set_control("room", 0.12);
                self.comp.set_bypassed(false);
                self.comp.set_control("mode", 0.75); // VCA Glue
                self.comp.set_control("threshold", 0.36);
                self.comp.set_control("ratio", 0.50);
                self.comp.set_control("attack", 0.22);
                self.comp.set_control("release", 0.34);
                self.comp.set_control("makeup", 0.54);
                self.comp.set_control("mix", 0.85);
                self.flanger.set_bypassed(false);
                self.flanger.set_control("rate", 0.22);
                self.flanger.set_control("depth", 0.76);
                self.flanger.set_control("manual", 0.28);
                self.flanger.set_control("feedback", 0.88);
                self.flanger.set_control("tzf", 0.0);
                self.flanger.set_control("stereo_width", 0.55);
                self.flanger.set_control("mix", 0.54);
                // Gritty BBD voicing: darker bucket-brigade, saturating regeneration
                self.flanger.set_control("grit", 0.70);
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mode", 0.33); // Plate-140
                self.reverb.set_control("mix", 0.18);
                self.wear.set_global(0.08);
                self.master_gain_norm = 0.54;
            }
            5 => {
                // RE-201 Dub Tape Echo: Tape Echo + Spring-636 + Analog Wear
                self.tape_echo.set_bypassed(false);
                self.tape_echo.set_control("heads", 0.65);
                self.tape_echo.set_control("time", 0.42);
                self.tape_echo.set_control("feedback", 0.68);
                self.tape_echo.set_control("wow_flutter", 0.45);
                self.tape_echo.set_control("tape_sat", 0.55);
                self.tape_echo.set_control("ping_pong", 0.75);
                self.tape_echo.set_control("mix", 0.48);
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mode", 0.66); // Spring
                self.reverb.set_control("mix", 0.25);
                self.wear.set_global(0.35);
            }
            6 => {
                // Boutique Clean Jazz: Clean Twin Tube Amp -> 1x12 -> Opto LA-2A -> Chorus -> Hall
                self.tube_amp.set_bypassed(false);
                self.tube_amp.set_control("voicing", 0.0); // Clean Twin
                self.tube_amp.set_control("gain", 0.32);
                self.cab_ir.set_bypassed(false);
                self.cab_ir.set_control("cab_select", 0.0);
                self.comp.set_bypassed(false);
                self.comp.set_control("mode", 0.50); // Opto LA-2A
                self.comp.set_control("threshold", 0.55);
                self.mod_rack.set_bypassed(false);
                self.mod_rack.set_control("mode", 0.0); // JUN-6 Chorus
                self.mod_rack.set_control("mix", 0.32);
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mode", 0.0); // Hall
                self.reverb.set_control("mix", 0.28);
            }
            _ => {
                // Full Studio Channel Strip: Gate -> Tube Amp -> Cab -> VM-COMP -> Pro-Q -> Flanger -> Echo -> Reverb
                self.gate.set_bypassed(false);
                self.tube_amp.set_bypassed(false);
                self.tube_amp.set_control("voicing", 0.50); // British Crunch
                self.cab_ir.set_bypassed(false);
                self.cab_ir.set_control("cab_select", 0.42);
                self.comp.set_bypassed(false);
                self.comp.set_control("mode", 0.25); // FET 1176
                self.eq.set_bypassed(false);
                self.flanger.set_bypassed(false);
                self.flanger.set_control("mix", 0.25);
                self.tape_echo.set_bypassed(false);
                self.tape_echo.set_control("mix", 0.22);
                self.reverb.set_bypassed(false);
                self.reverb.set_control("mix", 0.20);
            }
        }
        self.refresh_curves();
    }

    #[inline]
    fn process_slots_and_wear(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        ext_sc: Option<(&[f32], &[f32])>,
    ) {
        let dual_blend = self.dual_amp_blend;
        let mut dual_amp_done = false;
        for slot in self.order {
            match slot {
                SlotId::NoiseGate => self.gate.process(left, right),
                SlotId::PedalDrive => self.drive.process(left, right),
                SlotId::TubeAmp | SlotId::NeuralAmp if dual_blend > 0.0 => {
                    if dual_amp_done {
                        continue;
                    }
                    dual_amp_done = true;
                    // Phase-aligned zero-allocation parallel TubeAmp + NeuralAmp blend
                    let n = left.len().min(right.len());
                    let chunk_cap = self.scratch_amp_l.len();
                    let neural_w = dual_blend;
                    let tube_w = 1.0 - neural_w;
                    let mut offset = 0usize;
                    while offset < n {
                        let len = (n - offset).min(chunk_cap);
                        let end = offset + len;
                        self.scratch_amp_l[..len].copy_from_slice(&left[offset..end]);
                        self.scratch_amp_r[..len].copy_from_slice(&right[offset..end]);
                        self.tube_amp
                            .process(&mut left[offset..end], &mut right[offset..end]);
                        self.neural_amp.process(
                            &mut self.scratch_amp_l[..len],
                            &mut self.scratch_amp_r[..len],
                        );
                        for i in 0..len {
                            left[offset + i] =
                                left[offset + i] * tube_w + self.scratch_amp_l[i] * neural_w;
                            right[offset + i] =
                                right[offset + i] * tube_w + self.scratch_amp_r[i] * neural_w;
                        }
                        offset = end;
                    }
                }
                SlotId::TubeAmp => self.tube_amp.process(left, right),
                SlotId::NeuralAmp => self.neural_amp.process(left, right),
                SlotId::CabIr => self.cab_ir.process(left, right),
                SlotId::Compressor => {
                    if let Some((sc_l, sc_r)) = ext_sc {
                        self.comp.process_with_sidechain(left, right, sc_l, sc_r);
                    } else {
                        self.comp.process(left, right);
                    }
                }
                SlotId::DynamicEq => self.eq.process(left, right),
                SlotId::BbdFlanger => self.flanger.process(left, right),
                SlotId::ModRack => self.mod_rack.process(left, right),
                SlotId::TapeEcho => self.tape_echo.process(left, right),
                SlotId::Reverb => self.reverb.process(left, right),
            }
        }
        self.wear.process(left, right);
    }

    /// Zero-allocation real-time stereo block processing.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_inner(left, right, None);
    }

    /// Zero-allocation real-time stereo block processing with an external sidechain key bus
    /// routed directly into the `SlotId::Compressor` (`VM-COMP`) detector.
    pub fn process_with_sidechain(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        sc_left: &[f32],
        sc_right: &[f32],
    ) {
        self.process_inner(left, right, Some((sc_left, sc_right)));
    }

    fn process_inner(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        ext_sc: Option<(&[f32], &[f32])>,
    ) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }

        let master_db = (self.master_gain_norm - 0.5) * 48.0;
        let master_lin = db_to_lin(master_db);

        let split_active = self.split_low_hz > 0.0;
        let parallel_active = self.parallel_dry_mix > 0.0;

        if !split_active && !parallel_active {
            // Fast serial path (bit-identical to pure serial processing)
            let copy_n = n.min(self.scratch_in_l.len());
            self.scratch_in_l[..copy_n].copy_from_slice(&left[..copy_n]);
            self.scratch_in_r[..copy_n].copy_from_slice(&right[..copy_n]);

            let sc_slice = ext_sc.map(|(sl, sr)| {
                (&sl[..n.min(sl.len())], &sr[..n.min(sr.len())])
            });
            self.process_slots_and_wear(&mut left[..n], &mut right[..n], sc_slice);

            // Master output trim (-24 .. +24 dB, 0.5 = 0 dB) + transparent safety limiter
            // (never lets the host hard-clip at 0 dBFS, which is what made hot presets sound coarse).
            for i in 0..n {
                let (l, r) = self.limiter.tick(left[i] * master_lin, right[i] * master_lin);
                left[i] = l;
                right[i] = r;
            }

            // Update live telemetry
            let (gr_l, gr_r) = if self.comp.bypassed() {
                (0.0, 0.0)
            } else {
                self.comp.last_gr_db()
            };
            self.telemetry.push_gr(gr_l, gr_r);
            self.telemetry.update_io_meters(
                &self.scratch_in_l[..copy_n],
                &self.scratch_in_r[..copy_n],
                &left[..copy_n],
                &right[..copy_n],
            );
            return;
        }

        // Zero-allocation chunked parallel dry / LR4 frequency-split routing
        let chunk_cap = self.scratch_in_l.len();
        let dry_mix = self.parallel_dry_mix;
        let wet_mix = 1.0 - dry_mix;
        let mut offset = 0usize;
        let mut last_len = 0usize;

        while offset < n {
            let len = (n - offset).min(chunk_cap);
            let end = offset + len;
            self.scratch_in_l[..len].copy_from_slice(&left[offset..end]);
            self.scratch_in_r[..len].copy_from_slice(&right[offset..end]);

            if split_active {
                for i in 0..len {
                    let in_l = left[offset + i];
                    let in_r = right[offset + i];
                    self.scratch_low_l[i] = self.split_lp2_l.tick(self.split_lp1_l.tick(in_l));
                    self.scratch_low_r[i] = self.split_lp2_r.tick(self.split_lp1_r.tick(in_r));
                    left[offset + i] = self.split_hp2_l.tick(self.split_hp1_l.tick(in_l));
                    right[offset + i] = self.split_hp2_r.tick(self.split_hp1_r.tick(in_r));
                }
            }

            let sc_slice = ext_sc.map(|(sl, sr)| {
                let s_l = if offset < sl.len() { &sl[offset..end.min(sl.len())] } else { &[] };
                let s_r = if offset < sr.len() { &sr[offset..end.min(sr.len())] } else { &[] };
                (s_l, s_r)
            });
            self.process_slots_and_wear(&mut left[offset..end], &mut right[offset..end], sc_slice);

            for i in 0..len {
                let mut l = left[offset + i];
                let mut r = right[offset + i];
                if split_active {
                    l += self.scratch_low_l[i];
                    r += self.scratch_low_r[i];
                }
                if parallel_active {
                    l = l * wet_mix + self.scratch_in_l[i] * dry_mix;
                    r = r * wet_mix + self.scratch_in_r[i] * dry_mix;
                }
                let (ol, or) = self.limiter.tick(l * master_lin, r * master_lin);
                left[offset + i] = ol;
                right[offset + i] = or;
            }

            last_len = len;
            offset = end;
        }

        // Update live telemetry on final chunk
        let (gr_l, gr_r) = if self.comp.bypassed() {
            (0.0, 0.0)
        } else {
            self.comp.last_gr_db()
        };
        self.telemetry.push_gr(gr_l, gr_r);
        let tail_start = n - last_len;
        self.telemetry.update_io_meters(
            &self.scratch_in_l[..last_len],
            &self.scratch_in_r[..last_len],
            &left[tail_start..n],
            &right[tail_start..n],
        );
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Set parallel dual-amp blend between `TubeAmp` and `NeuralAmp` (`0.0..=1.0`).
    /// - `0.0`: normal serial fast-path (default).
    /// - `0.0 < blend <= 1.0`: runs `TubeAmp` and `NeuralAmp` in phase-aligned parallel
    ///   with zero heap allocations and crossfades `tube * (1 - blend) + neural * blend`.
    #[inline]
    pub fn set_dual_amp_blend(&mut self, blend: f32) {
        self.dual_amp_blend = blend.clamp(0.0, 1.0);
    }

    /// Current parallel dual-amp blend (`0.0..=1.0`).
    #[inline]
    pub fn dual_amp_blend(&self) -> f32 {
        self.dual_amp_blend
    }

    /// Enable or disable zero-allocation Type-I symmetric FIR linear-phase mode on `DynamicEq`.
    #[inline]
    pub fn set_eq_linear_phase(&mut self, enabled: bool) {
        self.eq.set_linear_phase(enabled);
    }

    /// Returns whether `DynamicEq` linear-phase FIR mode is enabled.
    #[inline]
    pub fn eq_linear_phase(&self) -> bool {
        self.eq.linear_phase()
    }

    /// Total processing latency in samples across active slots (e.g. Dynamics Limiter lookahead
    /// and DynamicEq linear-phase FIR group delay).
    pub fn latency_samples(&self) -> usize {
        let mut lat = 0usize;
        if !self.gate.bypassed() {
            lat += self.gate.latency_samples();
        }
        if !self.drive.bypassed() {
            lat += self.drive.latency_samples();
        }
        if self.dual_amp_blend > 0.0 {
            let tube_lat = if self.tube_amp.bypassed() {
                0
            } else {
                self.tube_amp.latency_samples()
            };
            let neural_lat = if self.neural_amp.bypassed() {
                0
            } else {
                self.neural_amp.latency_samples()
            };
            lat += tube_lat.max(neural_lat);
        } else {
            if !self.tube_amp.bypassed() {
                lat += self.tube_amp.latency_samples();
            }
            if !self.neural_amp.bypassed() {
                lat += self.neural_amp.latency_samples();
            }
        }
        if !self.cab_ir.bypassed() {
            lat += self.cab_ir.latency_samples();
        }
        if !self.comp.bypassed() {
            lat += self.comp.latency_samples();
        }
        if !self.eq.bypassed() {
            lat += self.eq.latency_samples();
        }
        if !self.flanger.bypassed() {
            lat += self.flanger.latency_samples();
        }
        if !self.mod_rack.bypassed() {
            lat += self.mod_rack.latency_samples();
        }
        if !self.tape_echo.bypassed() {
            lat += self.tape_echo.latency_samples();
        }
        if !self.reverb.bypassed() {
            lat += self.reverb.latency_samples();
        }
        lat
    }

    /// Estimated reverb/delay tail length in samples when space slots are active.
    pub fn tail_samples(&self) -> usize {
        self.tape_echo
            .tail_samples()
            .saturating_add(self.reverb.tail_samples())
            .min(i32::MAX as usize - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_process_cleanly() {
        assert!(VolkerChain::preset_count() >= 213);
        assert_eq!(VolkerChain::preset_count(), PRESET_NAMES.len());
        assert_eq!(VolkerChain::preset_name(0), "Modern Metal NAM Rig");
        let mut chain = VolkerChain::new(48000.0);
        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        for p in 0..VolkerChain::preset_count() {
            chain.load_preset(p);
            for i in 0..256 {
                let s = (i as f32 * 0.09).sin() * 0.4;
                l[i] = s;
                r[i] = s;
            }
            chain.process(&mut l, &mut r);
            assert!(
                l.iter().all(|x| x.is_finite()),
                "preset {p} ({}) produced NaN/Inf",
                VolkerChain::preset_name(p)
            );
            assert!(
                r.iter().all(|x| x.is_finite()),
                "preset {p} ({}) produced NaN/Inf",
                VolkerChain::preset_name(p)
            );
        }
    }

    #[test]
    fn slot_reordering_preserves_all_slots() {
        let mut chain = VolkerChain::new(48000.0);
        chain.move_slot(7, 1);
        assert_eq!(chain.order[1], SlotId::BbdFlanger);
        assert_eq!(chain.order.len(), NUM_SLOTS);
    }

    #[test]
    fn match_eq_to_profile_enables_eq_and_updates_curve() {
        let mut chain = VolkerChain::new(48000.0);
        chain.set_slot_bypass(SlotId::DynamicEq as usize, true);
        assert!(chain.is_slot_bypassed(SlotId::DynamicEq as usize));

        let source = [-20.0, -18.0, -16.0, -14.0, -12.0, -14.0, -18.0, -22.0];
        let target = [-14.0, -14.0, -16.0, -18.0, -16.0, -14.0, -12.0, -12.0];
        chain.match_eq_to_profile(&source, &target, 1.0);

        assert!(!chain.is_slot_bypassed(SlotId::DynamicEq as usize));
        assert!(chain.telemetry.eq_curve_db.iter().all(|v| v.is_finite()));
        assert!(chain.telemetry.eq_curve_db.iter().any(|v| v.abs() > 1.0));
    }

    fn dft_mag(samples: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let n = samples.len() as f32;
        let w = 2.0 * core::f32::consts::PI * freq_hz / sr;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &s) in samples.iter().enumerate() {
            let ph = (w as f64) * (i as f64);
            re += (s as f64) * ph.cos();
            im -= (s as f64) * ph.sin();
        }
        ((re * re + im * im).sqrt() / (n as f64)) as f32
    }

    #[test]
    fn parallel_and_split_routing_serial_identity_and_sub_bass_thd() {
        let sr = 48_000.0_f32;
        let n = 4800usize; // 100 ms (exact integer cycles of 60 Hz and 1000 Hz)

        let make_signal = || -> (Vec<f32>, Vec<f32>) {
            let mut l = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];
            for i in 0..n {
                let t = i as f32 / sr;
                let s = 0.45 * (2.0 * core::f32::consts::PI * 60.0 * t).sin()
                    + 0.45 * (2.0 * core::f32::consts::PI * 1000.0 * t).sin();
                l[i] = s;
                r[i] = s;
            }
            (l, r)
        };

        let make_drive_chain = || {
            let mut c = VolkerChain::new(sr);
            for s in 0..NUM_SLOTS {
                c.set_slot_bypass(s, true);
            }
            c.drive.set_bypassed(false);
            c.drive.set_control("mode", 1.0); // Fuzz
            c.drive.set_control("drive", 1.0);
            c.drive.set_control("tone", 0.65);
            c.drive.set_control("level", 0.70);
            c.drive.set_control("mix", 1.0);
            c.tube_amp.set_bypassed(false);
            c.tube_amp.set_control("voicing", 0.75); // High-Gain
            c.tube_amp.set_control("gain", 0.90);
            c.tube_amp.set_control("bass", 0.75);
            c.tube_amp.set_control("mid", 0.55);
            c.tube_amp.set_control("treble", 0.60);
            c.tube_amp.set_control("master", 0.55);
            c.master_gain_norm = 0.5;
            c
        };

        // 1. Bit-identical check: split_low_hz = 0.0 & parallel_dry_mix = 0.0 == default serial
        let mut chain_default = make_drive_chain();
        let (mut def_l, mut def_r) = make_signal();
        chain_default.process(&mut def_l, &mut def_r);

        let mut chain_explicit_zero = make_drive_chain();
        chain_explicit_zero.set_split_low_hz(0.0);
        chain_explicit_zero.set_parallel_dry_mix(0.0);
        let (mut z_l, mut z_r) = make_signal();
        chain_explicit_zero.process(&mut z_l, &mut z_r);

        for i in 0..n {
            assert_eq!(def_l[i].to_bits(), z_l[i].to_bits(), "serial L bit mismatch at {i}");
            assert_eq!(def_r[i].to_bits(), z_r[i].to_bits(), "serial R bit mismatch at {i}");
        }

        // 2. Frequency-split routing at 180 Hz:
        //    60 Hz sub-bass stays clean (very low THD), while 1 kHz is heavily distorted!
        let mut chain_split = make_drive_chain();
        chain_split.set_split_low_hz(180.0);
        let (mut sp_l, mut sp_r) = make_signal();
        chain_split.process(&mut sp_l, &mut sp_r);

        // Analyze steady-state tail (second half = 2400 samples = 50 ms = 3 cycles of 60 Hz, 50 cycles of 1 kHz)
        let tail_serial = &def_l[2400..];
        let tail_split = &sp_l[2400..];

        let thd_60 = |buf: &[f32]| -> f32 {
            let f1 = dft_mag(buf, 60.0, sr).max(1e-6);
            let h2 = dft_mag(buf, 120.0, sr);
            let h3 = dft_mag(buf, 180.0, sr);
            let h4 = dft_mag(buf, 240.0, sr);
            let h5 = dft_mag(buf, 300.0, sr);
            (h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5).sqrt() / f1
        };
        let thd_1k = |buf: &[f32]| -> f32 {
            let f1 = dft_mag(buf, 1000.0, sr).max(1e-6);
            let h2 = dft_mag(buf, 2000.0, sr);
            let h3 = dft_mag(buf, 3000.0, sr);
            let h4 = dft_mag(buf, 4000.0, sr);
            let h5 = dft_mag(buf, 5000.0, sr);
            (h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5).sqrt() / f1
        };

        let serial_60_thd = thd_60(tail_serial);
        let split_60_thd = thd_60(tail_split);
        let split_1k_thd = thd_1k(tail_split);
        let split_60_fund = dft_mag(tail_split, 60.0, sr);

        assert!(
            split_60_fund > 0.15,
            "60 Hz sub-bass fundamental should be preserved cleanly (got {split_60_fund})"
        );
        assert!(
            split_60_thd < 0.05 && split_60_thd < serial_60_thd * 0.25,
            "180 Hz split should keep 60 Hz sub-bass clean: split_thd={split_60_thd:.4}, serial_thd={serial_60_thd:.4}"
        );
        assert!(
            split_1k_thd > 0.10,
            "1 kHz should still be distorted through the pedal chain: split_1k_thd={split_1k_thd:.4}"
        );

        // 3. Host BPM and Dual-IR chain delegation sanity
        chain_split.set_host_bpm(140.0);
        assert_eq!(chain_split.host_bpm(), 140.0);
        chain_split.load_cab_ir_b(&[1.0, 0.0], &[1.0, 0.0], sr);
        chain_split.set_cab_ir_blend(0.5);
        assert_eq!(chain_split.cab_ir_blend(), 0.5);
    }

    #[test]
    fn host_bpm_tempo_sync_tape_echo_and_mod_fx() {
        let mut chain = VolkerChain::new(48_000.0);

        // 120 BPM + Quarter note -> 500.0 ms
        chain.set_host_bpm(120.0);
        chain.set_echo_sync(SyncDivision::Quarter);
        assert_eq!(chain.echo_sync(), SyncDivision::Quarter);
        assert!(
            (chain.tape_echo.target_time_ms() - 500.0).abs() < 1e-4,
            "expected 500.0 ms, got {}",
            chain.tape_echo.target_time_ms()
        );

        // 120 BPM + DottedEighth -> 375.0 ms
        chain.set_echo_sync(SyncDivision::DottedEighth);
        assert!(
            (chain.tape_echo.target_time_ms() - 375.0).abs() < 1e-4,
            "expected 375.0 ms, got {}",
            chain.tape_echo.target_time_ms()
        );

        // Switch back to Quarter and change host BPM to 150.0 -> dynamically updates to 400.0 ms
        chain.set_echo_sync(SyncDivision::Quarter);
        chain.set_host_bpm(150.0);
        assert!(
            (chain.tape_echo.target_time_ms() - 400.0).abs() < 1e-4,
            "expected 400.0 ms, got {}",
            chain.tape_echo.target_time_ms()
        );

        // Verify ModRack & BbdFlanger tempo sync at 120 BPM
        chain.set_host_bpm(120.0);
        chain.set_mod_sync(SyncDivision::Quarter);
        assert_eq!(chain.mod_sync(), SyncDivision::Quarter);
        let expected_hz = 120.0 / (60.0 * 1.0 * 4.0); // 0.5 Hz
        assert!(
            (chain.flanger.active_rate_hz() - expected_hz).abs() < 1e-5,
            "expected flanger rate {expected_hz} Hz, got {}",
            chain.flanger.active_rate_hz()
        );
        assert!(
            (chain.mod_rack.active_rate_hz() - expected_hz).abs() < 1e-5,
            "expected mod_rack rate {expected_hz} Hz, got {}",
            chain.mod_rack.active_rate_hz()
        );

        // Dynamic BPM update to 150 BPM + Eighth -> 150 / (60 * 0.5 * 4) = 1.25 Hz
        chain.set_mod_sync(SyncDivision::Eighth);
        chain.set_host_bpm(150.0);
        let expected_hz_150 = 150.0 / (60.0 * 0.5 * 4.0); // 1.25 Hz
        assert!((chain.flanger.active_rate_hz() - expected_hz_150).abs() < 1e-5);
        assert!((chain.mod_rack.active_rate_hz() - expected_hz_150).abs() < 1e-5);

        // Returning to Free restores manual knob control
        chain.tape_echo.set_control("time", 0.0); // 20 ms
        chain.set_echo_sync(SyncDivision::Free);
        assert!((chain.tape_echo.target_time_ms() - 20.0).abs() < 1e-4);

        chain.flanger.set_control("rate", 0.0); // 0.05 Hz
        chain.mod_rack.set_control("rate", 0.0); // 0.08 Hz
        chain.set_mod_sync(SyncDivision::Free);
        assert!((chain.flanger.active_rate_hz() - 0.05).abs() < 1e-5);
        assert!((chain.mod_rack.active_rate_hz() - 0.08).abs() < 1e-5);
    }

    #[test]
    fn linear_phase_eq_latency_reported_in_chain() {
        let mut chain = VolkerChain::new(48_000.0);
        // Bypass all slots first to isolate DynamicEq latency
        for idx in 0..NUM_SLOTS {
            chain.set_slot_bypass(idx, true);
        }
        assert_eq!(chain.latency_samples(), 0);

        // Enable DynamicEq in minimum-phase mode -> 0 samples latency
        chain.set_slot_bypass(SlotId::DynamicEq as usize, false);
        assert_eq!(chain.latency_samples(), 0);

        // Enable linear-phase FIR mode -> exact 127-sample group delay reported
        chain.set_eq_linear_phase(true);
        assert!(chain.eq_linear_phase());
        assert_eq!(chain.latency_samples(), 127);

        // Bypassing DynamicEq removes its latency from the chain total
        chain.set_slot_bypass(SlotId::DynamicEq as usize, true);
        assert_eq!(chain.latency_samples(), 0);

        // Unbypassing DynamicEq + enabling Limiter sums both latencies cleanly
        chain.set_slot_bypass(SlotId::DynamicEq as usize, false);
        chain.set_slot_bypass(SlotId::Compressor as usize, false);
        chain.comp.set_control("mode", 1.0); // Limiter
        let lim_lat = chain.comp.latency_samples();
        assert!(lim_lat > 0);
        assert_eq!(chain.latency_samples(), 127 + lim_lat);
    }

    #[test]
    fn chain_external_sidechain_ducks_quiet_main_signal() {
        let sr = 48_000.0_f32;
        let mut chain = VolkerChain::new(sr);
        for idx in 0..NUM_SLOTS {
            chain.set_slot_bypass(idx, true);
        }
        chain.set_slot_bypass(SlotId::Compressor as usize, false);
        chain.comp.set_control("mode", 0.75); // VcaGlue
        chain.comp.set_control("threshold", 0.50); // -24 dBFS
        chain.comp.set_control("ratio", 0.85);
        chain.comp.set_control("attack", 0.05);
        chain.comp.set_control("release", 0.25);
        chain.comp.set_control("makeup", 1.0 / 3.0);
        chain.comp.set_control("mix", 1.0);
        chain.reset();

        let n = 4096usize;
        let main_ref: Vec<f32> = (0..n)
            .map(|i| 0.02 * (2.0 * core::f32::consts::PI * 330.0 * i as f32 / sr).sin())
            .collect();
        let sc_silent = vec![0.0_f32; n];
        let sc_loud: Vec<f32> = (0..n)
            .map(|i| 0.90 * (2.0 * core::f32::consts::PI * 80.0 * i as f32 / sr).sin())
            .collect();

        let (mut l_dry, mut r_dry) = (main_ref.clone(), main_ref.clone());
        chain.process_with_sidechain(&mut l_dry, &mut r_dry, &sc_silent, &sc_silent);
        let rms_dry: f32 =
            (l_dry[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();

        chain.reset();
        let (mut l_duck, mut r_duck) = (main_ref.clone(), main_ref.clone());
        chain.process_with_sidechain(&mut l_duck, &mut r_duck, &sc_loud, &sc_loud);
        let rms_duck: f32 =
            (l_duck[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();

        let duck_db = 20.0 * (rms_duck / rms_dry.max(1e-12)).log10();
        assert!(
            duck_db < -6.0,
            "VolkerChain external sidechain should duck quiet main signal by >6 dB, got {duck_db:.2} dB"
        );
    }

    #[test]
    fn dual_amp_blend_parallel_tube_and_neural_exact_midpoint() {
        let sr = 48_000.0_f32;
        let setup_chain = || -> VolkerChain {
            let mut chain = VolkerChain::new(sr);
            for idx in 0..NUM_SLOTS {
                chain.set_slot_bypass(idx, true);
            }
            chain.master_gain_norm = 0.5; // 0 dB unity
            chain.wear.amount = 0.0;
            chain.tube_amp.set_control("voicing", 0.50);
            chain.tube_amp.set_control("gain", 0.45);
            chain.tube_amp.set_control("master", 0.40);
            chain.neural_amp.set_control("model", 0.50);
            chain.neural_amp.set_control("input_gain", 0.50);
            chain.neural_amp.set_control("output_gain", 0.45);
            chain
        };

        // 4096 samples (> 2048 scratch chunk size) exercises multi-chunk zero-alloc streaming
        let n = 4096usize;
        let src_l: Vec<f32> = (0..n)
            .map(|i| 0.08 * (2.0 * core::f32::consts::PI * 220.0 * i as f32 / sr).sin())
            .collect();
        let src_r: Vec<f32> = (0..n)
            .map(|i| 0.08 * (2.0 * core::f32::consts::PI * 330.0 * i as f32 / sr).sin())
            .collect();

        // 1. TubeAmp alone
        let mut chain_tube = setup_chain();
        chain_tube.set_slot_bypass(SlotId::TubeAmp as usize, false);
        chain_tube.reset();
        let (mut tube_l, mut tube_r) = (src_l.clone(), src_r.clone());
        chain_tube.process(&mut tube_l, &mut tube_r);

        // 2. NeuralAmp alone
        let mut chain_neural = setup_chain();
        chain_neural.set_slot_bypass(SlotId::NeuralAmp as usize, false);
        chain_neural.reset();
        let (mut neural_l, mut neural_r) = (src_l.clone(), src_r.clone());
        chain_neural.process(&mut neural_l, &mut neural_r);

        // Ensure the two amps produce distinct signals
        let diff_rms: f32 = (tube_l
            .iter()
            .zip(neural_l.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / n as f32)
            .sqrt();
        assert!(
            diff_rms > 1e-3,
            "TubeAmp and NeuralAmp must produce distinct responses (diff_rms={diff_rms:.6})"
        );

        // 3. Parallel Dual-Amp Blend at 0.5
        let mut chain_blend = setup_chain();
        chain_blend.set_slot_bypass(SlotId::TubeAmp as usize, false);
        chain_blend.set_slot_bypass(SlotId::NeuralAmp as usize, false);
        chain_blend.set_dual_amp_blend(0.5);
        assert!((chain_blend.dual_amp_blend() - 0.5).abs() < 1e-6);
        chain_blend.reset();
        let (mut blend_l, mut blend_r) = (src_l.clone(), src_r.clone());
        chain_blend.process(&mut blend_l, &mut blend_r);

        let mut max_err = 0.0_f32;
        for i in 0..n {
            assert!(blend_l[i].is_finite() && blend_r[i].is_finite());
            let exp_l = 0.5 * tube_l[i] + 0.5 * neural_l[i];
            let exp_r = 0.5 * tube_r[i] + 0.5 * neural_r[i];
            max_err = max_err
                .max((blend_l[i] - exp_l).abs())
                .max((blend_r[i] - exp_r).abs());
        }
        assert!(
            max_err < 1e-5,
            "Parallel dual-amp blend(0.5) should match exact phase-aligned midpoint (max_err={max_err:.8})"
        );
    }
}
