//! VOLKER Modular Signal Chain & Virtual Rig / Channel Strip Engine.
//!
//! Combines all 11 zero-dependency pure-Rust processors into a single reorderable,
//! zero-allocation real-time signal chain with bypassed slots costing zero CPU.

use crate::analog::{NoiseGate, PedalDrive, TubeAmp};
use crate::dsp::{db_to_lin, SafetyLimiter};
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
    limiter: SafetyLimiter,
    sample_rate: f32,
    scratch_in_l: Vec<f32>,
    scratch_in_r: Vec<f32>,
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
            limiter: SafetyLimiter::new(sr),
            sample_rate: sr,
            scratch_in_l: vec![0.0; 2048],
            scratch_in_r: vec![0.0; 2048],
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

    /// Load any built-in native preset (`0..VolkerChain::preset_count()`).
    /// Zero heap allocations — safe to call on the audio thread.
    pub fn load_preset(&mut self, idx: usize) {
        // Bypass everything first for clean preset recall
        for s in 0..NUM_SLOTS {
            self.set_slot_bypass(s, true);
        }
        self.wear.set_global(0.0);
        self.master_gain_norm = 0.5;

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

    /// Zero-allocation real-time stereo block processing.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        let copy_n = n.min(self.scratch_in_l.len());
        self.scratch_in_l[..copy_n].copy_from_slice(&left[..copy_n]);
        self.scratch_in_r[..copy_n].copy_from_slice(&right[..copy_n]);

        for slot in self.order {
            match slot {
                SlotId::NoiseGate => self.gate.process(&mut left[..n], &mut right[..n]),
                SlotId::PedalDrive => self.drive.process(&mut left[..n], &mut right[..n]),
                SlotId::TubeAmp => self.tube_amp.process(&mut left[..n], &mut right[..n]),
                SlotId::NeuralAmp => self.neural_amp.process(&mut left[..n], &mut right[..n]),
                SlotId::CabIr => self.cab_ir.process(&mut left[..n], &mut right[..n]),
                SlotId::Compressor => self.comp.process(&mut left[..n], &mut right[..n]),
                SlotId::DynamicEq => self.eq.process(&mut left[..n], &mut right[..n]),
                SlotId::BbdFlanger => self.flanger.process(&mut left[..n], &mut right[..n]),
                SlotId::ModRack => self.mod_rack.process(&mut left[..n], &mut right[..n]),
                SlotId::TapeEcho => self.tape_echo.process(&mut left[..n], &mut right[..n]),
                SlotId::Reverb => self.reverb.process(&mut left[..n], &mut right[..n]),
            }
        }

        self.wear.process(&mut left[..n], &mut right[..n]);

        // Master output trim (-24 .. +24 dB, 0.5 = 0 dB) + transparent safety limiter
        // (never lets the host hard-clip at 0 dBFS, which is what made hot presets sound coarse).
        let master_db = (self.master_gain_norm - 0.5) * 48.0;
        let master_lin = db_to_lin(master_db);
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
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Total processing latency in samples across active slots (e.g. Dynamics Limiter lookahead).
    pub fn latency_samples(&self) -> usize {
        let mut lat = 0usize;
        if !self.gate.bypassed() {
            lat += self.gate.latency_samples();
        }
        if !self.drive.bypassed() {
            lat += self.drive.latency_samples();
        }
        if !self.tube_amp.bypassed() {
            lat += self.tube_amp.latency_samples();
        }
        if !self.neural_amp.bypassed() {
            lat += self.neural_amp.latency_samples();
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
}
