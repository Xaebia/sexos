//! Moan DAW `BlockEffect` Bridge for VRIL.
//!
//! Provides [`VrilMoanEffect`], a zero-allocation stereo block effect adapter
//! matching `prowave_engine::BlockEffect` so VRIL can be mounted directly as a
//! native insert effect inside Moan.

use crate::acoustic_stage::{AcousticStage, MicArrayKind, Radiator4, RoomGeometry, StagePose};
use crate::chain::VolkerChain;
use crate::dsp::SyncDivision;
use crate::ir::IrInfo;
use crate::neural::ModelInfo;

/// Standard Moan plugin block size in frames (2.67 ms at 48 kHz).
pub const MOAN_PLUGIN_BLOCK: usize = 128;

/// Number of normalized `[0.0, 1.0]` macro parameters exposed to Moan.
pub const MOAN_NUM_PARAMS: usize = 24;

/// Drop-in `prowave_engine::BlockEffect` adapter wrapping [`VolkerChain`]
/// plus an optional physical 3D [`AcousticStage`] for PMS/SYMP multipole strings.
pub struct VrilMoanEffect {
    chain: VolkerChain,
    stage: AcousticStage,
    stage_enabled: bool,
    params: [f32; MOAN_NUM_PARAMS],
}

impl VrilMoanEffect {
    /// Construct a new VRIL Moan effect at sample rate `sr`.
    pub fn new(sr: f32) -> Self {
        let mut params = [0.5_f32; MOAN_NUM_PARAMS];
        params[0] = 0.0; // Preset 0
        params[1] = 0.5; // Master gain 0 dB
        params[2] = 0.0; // Analog wear off
        Self {
            chain: VolkerChain::new(sr),
            stage: AcousticStage::new(sr),
            stage_enabled: false,
            params,
        }
    }

    /// Set a normalized `[0.0, 1.0]` Moan parameter by index (`0..24`).
    ///
    /// Parameter map:
    /// - `0`: Preset select (`0..PRESET_NAMES.len()`)
    /// - `1`: Master output gain (`-24..+24 dB`, `0.5 = 0 dB`)
    /// - `2`: Analog wear global amount
    /// - `3`: Noise Gate threshold
    /// - `4`: Pedal Drive amount
    /// - `5`: Pedal Drive tone
    /// - `6`: Pedal Drive mix
    /// - `7`: Tube Amp gain
    /// - `8`: Tube Amp bass
    /// - `9`: Tube Amp mid
    /// - `10`: Tube Amp treble
    /// - `11`: Tube Amp sag
    /// - `12`: Neural Amp input gain
    /// - `13`: Neural Amp output gain
    /// - `14`: Cab IR mic position
    /// - `15`: Cab IR room
    /// - `16`: Compressor threshold
    /// - `17`: Compressor ratio
    /// - `18`: Compressor mix
    /// - `19`: Dynamic EQ output gain
    /// - `20`: BBD Flanger depth
    /// - `21`: BBD Flanger mix
    /// - `22`: Tape Echo feedback
    /// - `23`: Studio Reverb mix
    pub fn set_param(&mut self, index: usize, norm: f32) {
        if index >= MOAN_NUM_PARAMS {
            return;
        }
        let v = if norm.is_finite() {
            norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.params[index] = v;

        match index {
            0 => {
                let max_idx = VolkerChain::preset_count().saturating_sub(1);
                let preset = (v * max_idx as f32).round() as usize;
                self.chain.load_preset(preset);
            }
            1 => {
                self.chain.set_slot_param(11, 1, v);
            }
            2 => {
                self.chain.set_slot_param(11, 0, v);
            }
            3 => {
                self.chain.set_slot_param(0, 0, v);
            }
            4 => {
                self.chain.set_slot_param(1, 1, v);
            }
            5 => {
                self.chain.set_slot_param(1, 2, v);
            }
            6 => {
                self.chain.set_slot_param(1, 4, v);
            }
            7 => {
                self.chain.set_slot_param(2, 1, v);
            }
            8 => {
                self.chain.set_slot_param(2, 2, v);
            }
            9 => {
                self.chain.set_slot_param(2, 3, v);
            }
            10 => {
                self.chain.set_slot_param(2, 4, v);
            }
            11 => {
                self.chain.set_slot_param(2, 6, v);
            }
            12 => {
                self.chain.set_slot_param(3, 1, v);
            }
            13 => {
                self.chain.set_slot_param(3, 2, v);
            }
            14 => {
                self.chain.set_slot_param(4, 1, v);
            }
            15 => {
                self.chain.set_slot_param(4, 4, v);
            }
            16 => {
                self.chain.set_slot_param(5, 1, v);
            }
            17 => {
                self.chain.set_slot_param(5, 2, v);
            }
            18 => {
                self.chain.set_slot_param(5, 7, v);
            }
            19 => {
                self.chain.set_slot_param(6, 2, v);
            }
            20 => {
                self.chain.set_slot_param(7, 1, v);
            }
            21 => {
                self.chain.set_slot_param(7, 7, v);
            }
            22 => {
                self.chain.set_slot_param(9, 2, v);
            }
            23 => {
                self.chain.set_slot_param(10, 6, v);
            }
            _ => {}
        }
    }

    /// Read back the last stored normalized value for parameter `index`.
    #[inline]
    pub fn param(&self, index: usize) -> f32 {
        self.params.get(index).copied().unwrap_or(0.0)
    }

    /// Zero-allocation stereo block processing matching `prowave_engine::BlockEffect`.
    pub fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if n == 0 {
            return;
        }
        out_l[..n].copy_from_slice(&in_l[..n]);
        out_r[..n].copy_from_slice(&in_r[..n]);

        let mut offset = 0;
        while offset < n {
            let chunk = (n - offset).min(MOAN_PLUGIN_BLOCK);
            self.chain.process(
                &mut out_l[offset..offset + chunk],
                &mut out_r[offset..offset + chunk],
            );
            offset += chunk;
        }
    }

    /// Reported processing latency in samples (VRIL's UPOLS cab IR is zero-latency).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// Reset all DSP delay lines, envelopes, and filter states.
    pub fn reset(&mut self) {
        self.chain.reset();
        self.stage.reset();
    }

    /// Enable or disable the 3D physical [`AcousticStage`] post-stage processor.
    pub fn set_acoustic_stage_enabled(&mut self, enabled: bool) {
        self.stage_enabled = enabled;
    }

    /// Configure room geometry, source pose, and virtual mic array for the 3D stage.
    pub fn configure_stage(
        &mut self,
        room: RoomGeometry,
        pose: StagePose,
        mic: MicArrayKind,
        mic_xyz: [f32; 3],
    ) {
        self.stage.set_room(room);
        self.stage.set_source_pose(pose);
        self.stage.set_mic_array(mic, mic_xyz[0], mic_xyz[1], mic_xyz[2]);
    }

    /// Process a 4-channel `(W, X, Y, Z)` multipole radiator block from PMS or SYMP
    /// through the 3D [`AcousticStage`] and return the room-pressure bus for
    /// sympathetic string bleed or cab-to-string acoustic feedback.
    pub fn process_radiator(
        &mut self,
        w: &[f32],
        x: &[f32],
        y: &[f32],
        z: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        room_pressure_out: Option<&mut [f32]>,
    ) {
        self.stage
            .process_radiator_block(w, x, y, z, out_l, out_r, room_pressure_out);
        if self.stage_enabled {
            let n = out_l.len().min(out_r.len());
            let mut offset = 0;
            while offset < n {
                let chunk = (n - offset).min(MOAN_PLUGIN_BLOCK);
                self.chain.process(
                    &mut out_l[offset..offset + chunk],
                    &mut out_r[offset..offset + chunk],
                );
                offset += chunk;
            }
        }
    }

    /// Immutable access to the underlying 3D [`AcousticStage`].
    #[inline]
    pub fn stage(&self) -> &AcousticStage {
        &self.stage
    }

    /// Mutable access to the underlying 3D [`AcousticStage`].
    #[inline]
    pub fn stage_mut(&mut self) -> &mut AcousticStage {
        &mut self.stage
    }

    /// Convenience helper for single-sample multipole testing/integration.
    #[inline]
    pub fn tick_radiator(&mut self, rad: Radiator4) -> (f32, f32, f32) {
        self.stage.process_radiator_sample(rad)
    }

    /// Load one of VRIL's curated studio presets by index.
    pub fn load_preset(&mut self, idx: usize) {
        let wrapped = idx % VolkerChain::preset_count();
        let max_idx = VolkerChain::preset_count().saturating_sub(1).max(1);
        self.params[0] = wrapped as f32 / max_idx as f32;
        self.chain.load_preset(wrapped);
    }

    /// Load a `.nam` or `.aidax` neural amp model from JSON.
    pub fn load_neural_model_json(&mut self, json: &str) -> Result<ModelInfo, String> {
        self.chain.load_neural_model_json(json)
    }

    /// Load a custom cabinet impulse response from `.wav` bytes.
    pub fn load_cab_ir_wav(&mut self, bytes: &[u8]) -> Result<IrInfo, String> {
        self.chain.load_cab_ir_wav(bytes)
    }

    /// 1-click Reference Match EQ: configures the 8-band `DynamicEq` to match
    /// `source_db` toward `target_db` at `strength` (`0.0..=1.0`).
    pub fn match_eq_to_profile(
        &mut self,
        source_db: &[f32; 8],
        target_db: &[f32; 8],
        strength: f32,
    ) {
        self.chain.match_eq_to_profile(source_db, target_db, strength);
    }

    /// Load a secondary stereo cabinet IR (Slot B) for phase-aligned dual-IR blending.
    pub fn load_cab_ir_b(&mut self, ir_l: &[f32], ir_r: &[f32], src_sr: f32) -> IrInfo {
        self.chain.load_cab_ir_b(ir_l, ir_r, src_sr)
    }

    /// Set dual-IR cabinet blend (`0.0` = 100% IR A, `1.0` = 100% IR B).
    #[inline]
    pub fn set_cab_ir_blend(&mut self, blend: f32) {
        self.chain.set_cab_ir_blend(blend);
    }

    /// Set parallel dry/wet mix (`0.0` = 100% wet, `1.0` = 100% dry).
    #[inline]
    pub fn set_parallel_dry_mix(&mut self, mix: f32) {
        self.chain.set_parallel_dry_mix(mix);
    }

    /// Configure LR4 frequency-split routing (`0.0` disables frequency split).
    pub fn set_split_low_hz(&mut self, hz: f32) {
        self.chain.set_split_low_hz(hz);
    }

    /// Set host DAW tempo in BPM (`20.0..=300.0`) for tempo-synced Tape Echo & Mod FX.
    #[inline]
    pub fn set_host_bpm(&mut self, bpm: f32) {
        self.chain.set_host_bpm(bpm);
    }

    /// Set host-BPM tempo sync division for Tape Echo.
    #[inline]
    pub fn set_echo_sync(&mut self, div: SyncDivision) {
        self.chain.set_echo_sync(div);
    }

    /// Set host-BPM tempo sync division for BBD Flanger and ModRack.
    #[inline]
    pub fn set_mod_sync(&mut self, div: SyncDivision) {
        self.chain.set_mod_sync(div);
    }

    /// Immutable access to the underlying [`VolkerChain`].
    #[inline]
    pub fn chain(&self) -> &VolkerChain {
        &self.chain
    }

    /// Mutable access to the underlying [`VolkerChain`].
    #[inline]
    pub fn chain_mut(&mut self) -> &mut VolkerChain {
        &mut self.chain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::VoltEffect;

    #[test]
    fn moan_effect_stereo_processing_presets_and_params() {
        let mut fx = VrilMoanEffect::new(48_000.0);
        assert_eq!(fx.latency_samples(), 0);

        let mut in_l = [0.0_f32; MOAN_PLUGIN_BLOCK * 2];
        let mut in_r = [0.0_f32; MOAN_PLUGIN_BLOCK * 2];
        let mut out_l = [0.0_f32; MOAN_PLUGIN_BLOCK * 2];
        let mut out_r = [0.0_f32; MOAN_PLUGIN_BLOCK * 2];

        for i in 0..in_l.len() {
            let s = (i as f32 * 0.11).sin() * 0.45;
            in_l[i] = s;
            in_r[i] = s * 0.9;
        }

        // Verify all presets process cleanly with zero allocations on stack buffers
        for p in 0..VolkerChain::preset_count() {
            fx.load_preset(p);
            fx.process(&in_l, &in_r, &mut out_l, &mut out_r);
            assert!(
                out_l.iter().all(|x| x.is_finite()),
                "preset {p} left produced non-finite output"
            );
            assert!(
                out_r.iter().all(|x| x.is_finite()),
                "preset {p} right produced non-finite output"
            );
            assert!(
                out_l.iter().any(|x| x.abs() > 1e-5),
                "preset {p} produced silence on active input"
            );
        }

        // Verify parameter updates
        fx.set_param(1, 0.75); // master gain
        assert!((fx.chain().master_gain_norm - 0.75).abs() < 1e-6);
        assert!((fx.param(1) - 0.75).abs() < 1e-6);

        // Out-of-bounds parameter index is safely ignored
        fx.set_param(99, 0.5);

        // Sweeping all 24 parameters stays finite
        for idx in 0..MOAN_NUM_PARAMS {
            fx.set_param(idx, 0.6);
        }
        fx.process(&in_l, &in_r, &mut out_l, &mut out_r);
        assert!(out_l.iter().all(|x| x.is_finite()));
        assert!(out_r.iter().all(|x| x.is_finite()));

        fx.reset();
    }

    #[test]
    fn moan_effect_pro_features_match_eq_dual_ir_split_and_bpm_sync() {
        let mut fx = VrilMoanEffect::new(48_000.0);

        let src = [-18.0, -16.0, -14.0, -12.0, -12.0, -14.0, -16.0, -20.0];
        let tgt = [-12.0, -12.0, -14.0, -16.0, -14.0, -12.0, -10.0, -10.0];
        fx.match_eq_to_profile(&src, &tgt, 0.85);
        assert!(!fx.chain().eq.bypassed());

        fx.load_cab_ir_b(&[1.0, 0.0], &[1.0, 0.0], 48_000.0);
        fx.set_cab_ir_blend(0.4);
        assert!((fx.chain().cab_ir_blend() - 0.4).abs() < 1e-6);

        fx.set_parallel_dry_mix(0.25);
        assert!((fx.chain().parallel_dry_mix() - 0.25).abs() < 1e-6);

        fx.set_split_low_hz(160.0);
        assert!((fx.chain().split_low_hz() - 160.0).abs() < 1e-4);

        fx.set_host_bpm(120.0);
        fx.set_echo_sync(SyncDivision::Quarter);
        fx.set_mod_sync(SyncDivision::Eighth);
        assert!((fx.chain().tape_echo.target_time_ms() - 500.0).abs() < 1e-4);
        assert!((fx.chain().flanger.active_rate_hz() - 1.0).abs() < 1e-5);
        assert!((fx.chain().mod_rack.active_rate_hz() - 1.0).abs() < 1e-5);

        fx.set_host_bpm(150.0);
        assert!((fx.chain().tape_echo.target_time_ms() - 400.0).abs() < 1e-4);

        let in_l = [0.25_f32; MOAN_PLUGIN_BLOCK];
        let in_r = [0.25_f32; MOAN_PLUGIN_BLOCK];
        let mut out_l = [0.0_f32; MOAN_PLUGIN_BLOCK];
        let mut out_r = [0.0_f32; MOAN_PLUGIN_BLOCK];
        fx.process(&in_l, &in_r, &mut out_l, &mut out_r);
        assert!(out_l.iter().all(|x| x.is_finite()));
        assert!(out_r.iter().all(|x| x.is_finite()));
    }
}
