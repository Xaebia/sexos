//! Multi-instrument preset blender & 2D X/Y morpher (`PresetBlender`).
//!
//! Blends up to 4 simultaneous [`PmsInstrument`] layers (corners A, B, C, D) with:
//! - 2D bilinear X/Y morphing (`morph_x`, `morph_y` in `0.0..=1.0`)
//! - Per-layer key-range splits, velocity splits, transpose, pan, and gain
//! - Unified macro forwarding (expression, wear, tuning, micro-tuning)
//! - Zero-allocation audio rendering for blocks up to `SCRATCH_LEN` (Sexos real-time safe)
//! - Implements [`PmsInstrument`] itself so blended hybrids drop into [`crate::moan::PmsRack`]
//!   or any SYMP/Moan channel identically to a single instrument.

use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::suite::InstrumentDef;
use crate::wear::Wear;

pub const MAX_BLEND_LAYERS: usize = 4;
const SCRATCH_LEN: usize = 1024;

#[derive(Clone, Debug)]
pub struct BlendLayerConfig {
    pub instrument_id: &'static str,
    pub enabled: bool,
    pub gain: f32,
    /// Stereo pan in `-1.0` (left) .. `+1.0` (right).
    pub pan: f32,
    /// Semitone transpose applied to incoming MIDI notes.
    pub transpose: i8,
    /// Inclusive MIDI key range.
    pub key_low: u8,
    pub key_high: u8,
    /// Inclusive MIDI velocity range.
    pub vel_low: u8,
    pub vel_high: u8,
}

impl BlendLayerConfig {
    pub const fn new(instrument_id: &'static str) -> Self {
        Self {
            instrument_id,
            enabled: true,
            gain: 1.0,
            pan: 0.0,
            transpose: 0,
            key_low: 0,
            key_high: 127,
            vel_low: 1,
            vel_high: 127,
        }
    }

    pub const fn with_gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    pub const fn with_pan(mut self, pan: f32) -> Self {
        self.pan = pan;
        self
    }

    pub const fn with_transpose(mut self, transpose: i8) -> Self {
        self.transpose = transpose;
        self
    }

    pub const fn with_key_range(mut self, low: u8, high: u8) -> Self {
        self.key_low = low;
        self.key_high = high;
        self
    }
}

struct ActiveLayer {
    cfg: BlendLayerConfig,
    engine: Box<dyn PmsInstrument>,
}

static BLENDER_CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("morph_x", "Morph X (A/C <-> B/D)", ControlGroup::Performance, Some(16)),
    ControlSpec::new("morph_y", "Morph Y (A/B <-> C/D)", ControlGroup::Performance, Some(17)),
    ControlSpec::new("layer_a_gain", "Layer A Gain", ControlGroup::Performance, Some(20)),
    ControlSpec::new("layer_b_gain", "Layer B Gain", ControlGroup::Performance, Some(21)),
    ControlSpec::new("layer_c_gain", "Layer C Gain", ControlGroup::Performance, Some(22)),
    ControlSpec::new("layer_d_gain", "Layer D Gain", ControlGroup::Performance, Some(23)),
    ControlSpec::new("master_room", "Master Room", ControlGroup::Space, Some(91)),
    ControlSpec::new("master_brightness", "Master Brightness", ControlGroup::Resonator, Some(74)),
];

/// Blends 1..=4 physical modeling instruments with 2D X/Y morphing and splits.
pub struct PresetBlender {
    layers: Vec<ActiveLayer>,
    morph_x: f64,
    morph_y: f64,
    master_room: f64,
    master_brightness: f64,
    wear: Wear,
    tmp_l: [f32; SCRATCH_LEN],
    tmp_r: [f32; SCRATCH_LEN],
}

impl PresetBlender {
    /// Build a blender from up to 4 layer configs. Unknown IDs are skipped.
    pub fn new(configs: &[BlendLayerConfig], fs: f64, seed: u64) -> Option<Self> {
        let mut layers = Vec::with_capacity(configs.len().min(MAX_BLEND_LAYERS));
        for (i, cfg) in configs.iter().take(MAX_BLEND_LAYERS).enumerate() {
            if let Some(def) = InstrumentDef::find(cfg.instrument_id) {
                let engine = def.build(fs, seed.wrapping_add((i as u64 + 1) * 0x9E37_79B9));
                layers.push(ActiveLayer { cfg: cfg.clone(), engine });
            }
        }
        if layers.is_empty() {
            return None;
        }
        Some(Self {
            layers,
            morph_x: 0.5,
            morph_y: 0.0,
            master_room: 0.35,
            master_brightness: 0.5,
            wear: Wear::default(),
            tmp_l: [0.0; SCRATCH_LEN],
            tmp_r: [0.0; SCRATCH_LEN],
        })
    }

    /// Convenience 2-instrument linear morph (A <-> B controlled by `morph_x`).
    pub fn pair(id_a: &'static str, id_b: &'static str, mix: f64, fs: f64, seed: u64) -> Option<Self> {
        let mut b = Self::new(&[BlendLayerConfig::new(id_a), BlendLayerConfig::new(id_b)], fs, seed)?;
        b.morph_x = mix.clamp(0.0, 1.0);
        b.morph_y = 0.0;
        Some(b)
    }

    /// Curated studio hybrid presets ready for SYMP / Moan.
    pub fn preset_acoustic_harp_guitar(fs: f64, seed: u64) -> Self {
        let mut b = Self::new(
            &[
                BlendLayerConfig::new("classical_guitar").with_pan(-0.2),
                BlendLayerConfig::new("concert_harp").with_pan(0.2),
            ],
            fs,
            seed,
        )
        .expect("catalog contains guitar and harp");
        b.morph_x = 0.45;
        b
    }

    pub fn preset_cinematic_cello_horn(fs: f64, seed: u64) -> Self {
        let mut b = Self::new(
            &[
                BlendLayerConfig::new("solo_cello").with_pan(-0.25),
                BlendLayerConfig::new("french_horn_f").with_pan(0.25),
            ],
            fs,
            seed,
        )
        .expect("catalog contains cello and horn");
        b.morph_x = 0.50;
        b
    }

    pub fn preset_modern_grand_ep(fs: f64, seed: u64) -> Self {
        let mut b = Self::new(
            &[
                BlendLayerConfig::new("concert_grand").with_pan(-0.15),
                BlendLayerConfig::new("rhodes").with_pan(0.15),
            ],
            fs,
            seed,
        )
        .expect("catalog contains grand and rhodes");
        b.morph_x = 0.35;
        b
    }

    pub fn preset_hybrid_bass(fs: f64, seed: u64) -> Self {
        let mut b = Self::new(
            &[
                BlendLayerConfig::new("p_bass"),
                BlendLayerConfig::new("upright"),
            ],
            fs,
            seed,
        )
        .expect("catalog contains p_bass and upright");
        b.morph_x = 0.40;
        b
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_config(&self, idx: usize) -> Option<&BlendLayerConfig> {
        self.layers.get(idx).map(|l| &l.cfg)
    }

    pub fn layer_config_mut(&mut self, idx: usize) -> Option<&mut BlendLayerConfig> {
        self.layers.get_mut(idx).map(|l| &mut l.cfg)
    }

    pub fn set_morph(&mut self, x: f64, y: f64) {
        self.morph_x = x.clamp(0.0, 1.0);
        self.morph_y = y.clamp(0.0, 1.0);
    }

    pub fn morph(&self) -> (f64, f64) {
        (self.morph_x, self.morph_y)
    }

    /// Equal-power bilinear morph weights for 1, 2, 3, or 4 layers.
    pub fn layer_weights(&self) -> [f32; MAX_BLEND_LAYERS] {
        let x = self.morph_x as f32;
        let y = self.morph_y as f32;
        match self.layers.len() {
            0 => [0.0; 4],
            1 => [1.0, 0.0, 0.0, 0.0],
            2 => {
                // Equal-power A <-> B crossfade along morph_x
                let ang = x * core::f32::consts::FRAC_PI_2;
                [ang.cos(), ang.sin(), 0.0, 0.0]
            }
            3 => {
                let w_top = 1.0 - y;
                let ang = x * core::f32::consts::FRAC_PI_2;
                [
                    (w_top * ang.cos() * ang.cos()).sqrt(),
                    (w_top * ang.sin() * ang.sin()).sqrt(),
                    y.sqrt(),
                    0.0,
                ]
            }
            _ => {
                // 4-corner bilinear equal-power morph pad
                let wa = ((1.0 - x) * (1.0 - y)).sqrt();
                let wb = (x * (1.0 - y)).sqrt();
                let wc = ((1.0 - x) * y).sqrt();
                let wd = (x * y).sqrt();
                [wa, wb, wc, wd]
            }
        }
    }

    fn map_note(note: u8, transpose: i8) -> u8 {
        (note as i32 + transpose as i32).clamp(0, 127) as u8
    }
}

impl PmsInstrument for PresetBlender {
    fn note_on(&mut self, note: u8, velocity: u8) {
        for layer in &mut self.layers {
            if !layer.cfg.enabled {
                continue;
            }
            if note >= layer.cfg.key_low
                && note <= layer.cfg.key_high
                && velocity >= layer.cfg.vel_low
                && velocity <= layer.cfg.vel_high
            {
                let n = Self::map_note(note, layer.cfg.transpose);
                layer.engine.note_on(n, velocity);
            }
        }
    }

    fn note_off(&mut self, note: u8) {
        for layer in &mut self.layers {
            let n = Self::map_note(note, layer.cfg.transpose);
            layer.engine.note_off(n);
        }
    }

    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        for layer in &mut self.layers {
            let n = Self::map_note(note, layer.cfg.transpose);
            layer.engine.note_off_velocity(n, velocity);
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = value as f64 / 127.0;
        match cc {
            16 => self.morph_x = norm,
            17 => self.morph_y = norm,
            20..=23 => {
                let idx = (cc - 20) as usize;
                if let Some(l) = self.layers.get_mut(idx) {
                    l.cfg.gain = (norm * 1.5) as f32;
                }
            }
            _ => {
                for layer in &mut self.layers {
                    layer.engine.control_change(cc, value);
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        for layer in &mut self.layers {
            layer.engine.pitch_bend(value_14bit);
        }
    }

    fn set_bend_range(&mut self, semitones: f64) {
        for layer in &mut self.layers {
            layer.engine.set_bend_range(semitones);
        }
    }

    fn channel_pressure(&mut self, v: f64) {
        for layer in &mut self.layers {
            layer.engine.channel_pressure(v);
        }
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        for layer in &mut self.layers {
            let n = Self::map_note(note, layer.cfg.transpose);
            layer.engine.poly_pressure(n, v);
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        for layer in &mut self.layers {
            let n = Self::map_note(note, layer.cfg.transpose);
            layer.engine.note_bend(n, semitones);
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        for layer in &mut self.layers {
            let n = Self::map_note(note, layer.cfg.transpose);
            layer.engine.note_timbre(n, v);
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        BLENDER_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "morph_x" => self.morph_x = v,
            "morph_y" => self.morph_y = v,
            "layer_a_gain" => if let Some(l) = self.layers.get_mut(0) { l.cfg.gain = (v * 1.5) as f32; },
            "layer_b_gain" => if let Some(l) = self.layers.get_mut(1) { l.cfg.gain = (v * 1.5) as f32; },
            "layer_c_gain" => if let Some(l) = self.layers.get_mut(2) { l.cfg.gain = (v * 1.5) as f32; },
            "layer_d_gain" => if let Some(l) = self.layers.get_mut(3) { l.cfg.gain = (v * 1.5) as f32; },
            "master_room" => {
                self.master_room = v;
                for layer in &mut self.layers {
                    let _ = layer.engine.set_control("room", v);
                }
            }
            "master_brightness" => {
                self.master_brightness = v;
                for layer in &mut self.layers {
                    if !layer.engine.set_control("brightness", v) {
                        let _ = layer.engine.set_control("tone", v);
                    }
                }
            }
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        match id {
            "morph_x" => Some(self.morph_x),
            "morph_y" => Some(self.morph_y),
            "layer_a_gain" => Some(self.layers.first().map(|l| (l.cfg.gain as f64 / 1.5).clamp(0.0, 1.0)).unwrap_or(0.0)),
            "layer_b_gain" => Some(self.layers.get(1).map(|l| (l.cfg.gain as f64 / 1.5).clamp(0.0, 1.0)).unwrap_or(0.0)),
            "layer_c_gain" => Some(self.layers.get(2).map(|l| (l.cfg.gain as f64 / 1.5).clamp(0.0, 1.0)).unwrap_or(0.0)),
            "layer_d_gain" => Some(self.layers.get(3).map(|l| (l.cfg.gain as f64 / 1.5).clamp(0.0, 1.0)).unwrap_or(0.0)),
            "master_room" => Some(self.master_room),
            "master_brightness" => Some(self.master_brightness),
            _ => None,
        }
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let mut w = wear;
            w.seed = wear.seed.wrapping_add(i as u64);
            layer.engine.set_wear(w);
        }
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        for layer in &mut self.layers {
            layer.engine.set_tuning_hz(a4);
        }
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        for layer in &mut self.layers {
            layer.engine.set_micro_tuning(cents);
        }
    }

    fn panic(&mut self) {
        for layer in &mut self.layers {
            layer.engine.panic();
        }
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let total = out_l.len().min(out_r.len());
        out_l[..total].fill(0.0);
        out_r[..total].fill(0.0);

        let weights = self.layer_weights();
        let mut offset = 0;
        while offset < total {
            let chunk = SCRATCH_LEN.min(total - offset);
            for (idx, layer) in self.layers.iter_mut().enumerate() {
                if !layer.cfg.enabled {
                    continue;
                }
                let w = weights[idx] * layer.cfg.gain;
                if w <= 1e-6 {
                    continue;
                }
                layer.engine.render(&mut self.tmp_l[..chunk], &mut self.tmp_r[..chunk]);
                let pan = layer.cfg.pan.clamp(-1.0, 1.0);
                let g_l = w * (1.0 - 0.5 * pan.max(0.0));
                let g_r = w * (1.0 + 0.5 * pan.min(0.0));
                for i in 0..chunk {
                    out_l[offset + i] += self.tmp_l[i] * g_l;
                    out_r[offset + i] += self.tmp_r[i] * g_r;
                }
            }
            // Gentle soft clip to keep blended peaks bounded in [-1, 1]
            for i in 0..chunk {
                out_l[offset + i] = soft_limit(out_l[offset + i]);
                out_r[offset + i] = soft_limit(out_r[offset + i]);
            }
            offset += chunk;
        }
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.88 {
        x
    } else {
        x.signum() * (0.88 + 0.11 * ((a - 0.88) / 0.11).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    #[test]
    fn blender_morphs_smoothly_and_stays_bounded() {
        let mut b = PresetBlender::preset_acoustic_harp_guitar(FS, 42);
        b.set_morph(0.5, 0.0);
        b.note_on(60, 100);
        b.note_on(64, 96);
        b.note_on(67, 92);
        let (mut l, mut r) = (vec![0.0_f32; 12_000], vec![0.0_f32; 12_000]);
        b.render(&mut l, &mut r);
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0));
        let rms = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
        assert!(rms > 0.005, "blended chord too quiet: {rms}");
        b.panic();
    }

    #[test]
    fn four_corner_pad_weights_are_unit_power() {
        let b = PresetBlender::new(
            &[
                BlendLayerConfig::new("solo_violin"),
                BlendLayerConfig::new("flute"),
                BlendLayerConfig::new("classical_guitar"),
                BlendLayerConfig::new("concert_grand"),
            ],
            FS,
            7,
        )
        .unwrap();
        let w = b.layer_weights();
        let power: f32 = w.iter().map(|v| v * v).sum();
        assert!((power - 1.0).abs() < 1e-5, "expected unit power, got {power}");
    }
}
