//! SONAR-Style `ProChannel` Per-Strip Console Processor.
//!
//! Zero-allocation, `no_std`-compatible stereo channel strip combining:
//! 1. **Input HPF** — 20–300 Hz selectable 12 dB/oct Butterworth high-pass filter
//! 2. **Console / Tape Drive** — even-harmonic DC-blocked `AnalogWear` + console saturation (`0.0..=1.0`)
//! 3. **Channel Dynamics** — wraps [`StudioCompressor`] with 1-knob mode select
//!    (`VcaGlue` / `Fet1176` / `OptoLa2a`), threshold, ratio, and parallel mix
//! 4. **Console EQ** — wraps [`DynamicEq`] with `Clean` / `PultecTube` / `IronInductor` voicing
//!    and [`DynamicEq::match_spectral_profile`] pass-through
//! 5. **Output Trim & Bypass** — smoothed output trim, final DC blocking (`< -75 dBFS`),
//!    and bit-identical bypass.

use core::f32::consts::FRAC_1_SQRT_2;

use crate::dsp::{db_to_lin, fast_tanh, Biquad, BiquadKind, DcBlocker, Smoother};
use crate::dynamics::{CompTopology, StudioCompressor};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};
use crate::eq::{DynamicEq, EqVoicing, NUM_BANDS};
use crate::wear::AnalogWear;

/// Minimum selectable input HPF frequency (Hz).
pub const HPF_MIN_HZ: f32 = 20.0;
/// Maximum selectable input HPF frequency (Hz).
pub const HPF_MAX_HZ: f32 = 300.0;

/// 1-knob channel dynamics mode for [`ProChannel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProChannelCompMode {
    /// SSL-style bus/channel VCA glue compression.
    #[default]
    VcaGlue,
    /// Fast-attack 1176-style FET punch compression.
    Fet1176,
    /// Smooth program-dependent LA-2A-style optical leveling.
    OptoLa2a,
}

impl ProChannelCompMode {
    #[inline]
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 2.0).round() as usize;
        match idx {
            0 => Self::VcaGlue,
            1 => Self::Fet1176,
            _ => Self::OptoLa2a,
        }
    }

    #[inline]
    pub const fn to_norm(self) -> f32 {
        match self {
            Self::VcaGlue => 0.0,
            Self::Fet1176 => 0.5,
            Self::OptoLa2a => 1.0,
        }
    }

    #[inline]
    pub const fn to_topology(self) -> CompTopology {
        match self {
            Self::VcaGlue => CompTopology::VcaGlue,
            Self::Fet1176 => CompTopology::Fet1176,
            Self::OptoLa2a => CompTopology::OptoLa2a,
        }
    }
}

const CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("hpf_on", "HPF Enable", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("hpf_freq", "HPF Freq", ControlGroup::Eq, 0.21428572, false, "Hz"),
    ControlSpec::new("drive", "Console Drive", ControlGroup::Wear, 0.0, false, "%"),
    ControlSpec::new("comp_on", "Comp Enable", ControlGroup::Dynamics, 1.0, false, ""),
    ControlSpec::new("comp_mode", "Comp Mode", ControlGroup::Dynamics, 0.0, false, ""),
    ControlSpec::new("comp_thresh", "Comp Threshold", ControlGroup::Dynamics, 0.625, false, "dB"),
    ControlSpec::new("comp_ratio", "Comp Ratio", ControlGroup::Dynamics, 0.35, false, ":1"),
    ControlSpec::new("comp_mix", "Comp Mix", ControlGroup::Dynamics, 1.0, false, "%"),
    ControlSpec::new("eq_on", "EQ Enable", ControlGroup::Eq, 1.0, false, ""),
    ControlSpec::new("eq_voicing", "EQ Voicing", ControlGroup::Eq, 0.0, false, ""),
    ControlSpec::new("output_trim", "Output Trim", ControlGroup::Global, 0.5, true, "dB"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[inline]
fn sanitize(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
fn hpf_hz_to_norm(hz: f32) -> f32 {
    ((hz.clamp(HPF_MIN_HZ, HPF_MAX_HZ) - HPF_MIN_HZ) / (HPF_MAX_HZ - HPF_MIN_HZ)).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_hpf_hz(n: f32) -> f32 {
    HPF_MIN_HZ + n.clamp(0.0, 1.0) * (HPF_MAX_HZ - HPF_MIN_HZ)
}

#[inline]
fn thresh_db_to_norm(db: f32) -> f32 {
    ((db.clamp(-48.0, 0.0) + 48.0) / 48.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_thresh_db(n: f32) -> f32 {
    -48.0 + n.clamp(0.0, 1.0) * 48.0
}

#[inline]
fn ratio_to_norm(ratio: f32) -> f32 {
    let r = ratio.clamp(1.5, 20.0);
    ((r / 1.5).ln() / (20.0_f32 / 1.5).ln()).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_ratio(n: f32) -> f32 {
    1.5 * (20.0_f32 / 1.5).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn trim_db_to_norm(db: f32) -> f32 {
    ((db.clamp(-24.0, 24.0) + 24.0) / 48.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_trim_db(n: f32) -> f32 {
    -24.0 + n.clamp(0.0, 1.0) * 48.0
}

/// SONAR-style stereo console channel strip processor.
///
/// Strictly zero-allocation in both construction and [`ProChannel::process`].
pub struct ProChannel {
    sr: f32,

    // Stage 1: Input HPF (12 dB/oct Butterworth, 20–300 Hz)
    hpf_enabled: bool,
    hpf_hz: f32,
    hpf_l: Biquad,
    hpf_r: Biquad,

    // Stage 2: Console / Tape Drive (even-harmonic DC-blocked AnalogWear + saturation)
    console_drive: f32,
    wear: AnalogWear,
    drive_dc_l: DcBlocker,
    drive_dc_r: DcBlocker,

    // Stage 3: Channel Dynamics (StudioCompressor)
    comp_enabled: bool,
    comp_mode: ProChannelCompMode,
    comp_thresh_db: f32,
    comp_ratio: f32,
    comp_mix: f32,
    dynamics: StudioCompressor,

    // Stage 4: Console EQ (DynamicEq)
    eq_enabled: bool,
    eq_voicing: EqVoicing,
    eq: DynamicEq,

    // Stage 5: Output Trim, final DC blocker, and Bypass
    output_trim_db: f32,
    output_trim_sm: Smoother,
    out_dc_l: DcBlocker,
    out_dc_r: DcBlocker,
    bypass: bool,
}

impl Default for ProChannel {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl ProChannel {
    /// Construct a new `ProChannel` stereo console strip at sample rate `sr`.
    pub fn new(sr: f32) -> Self {
        let sr = sanitize(sr, 48000.0).max(8000.0);
        let hpf_hz = 80.0;
        let mut hpf_l = Biquad::bypass();
        let mut hpf_r = Biquad::bypass();
        hpf_l.set_params(BiquadKind::HighPass, hpf_hz, FRAC_1_SQRT_2, 0.0, sr);
        hpf_r.set_params(BiquadKind::HighPass, hpf_hz, FRAC_1_SQRT_2, 0.0, sr);

        let mut dynamics = StudioCompressor::new(sr);
        let comp_mode = ProChannelCompMode::VcaGlue;
        let comp_thresh_db = -18.0;
        let comp_ratio = norm_to_ratio(0.35);
        let comp_mix = 1.0;
        dynamics.set_control("mode", comp_mode.to_topology().to_norm());
        dynamics.set_control("threshold", thresh_db_to_norm(comp_thresh_db));
        dynamics.set_control("ratio", ratio_to_norm(comp_ratio));
        dynamics.set_control("mix", comp_mix);

        let eq = DynamicEq::new(sr);

        Self {
            sr,
            hpf_enabled: false,
            hpf_hz,
            hpf_l,
            hpf_r,
            console_drive: 0.0,
            wear: AnalogWear::new(sr),
            drive_dc_l: DcBlocker::new(sr),
            drive_dc_r: DcBlocker::new(sr),
            comp_enabled: true,
            comp_mode,
            comp_thresh_db,
            comp_ratio,
            comp_mix,
            dynamics,
            eq_enabled: true,
            eq_voicing: EqVoicing::Clean,
            eq,
            output_trim_db: 0.0,
            output_trim_sm: Smoother::new(1.0, 12.0, sr),
            out_dc_l: DcBlocker::new(sr),
            out_dc_r: DcBlocker::new(sr),
            bypass: false,
        }
    }

    /// Update sample rate for all stages.
    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sanitize(sr, 48000.0).max(8000.0);
        self.update_hpf();
        self.wear.set_sample_rate(self.sr);
        self.drive_dc_l.set_sample_rate(self.sr);
        self.drive_dc_r.set_sample_rate(self.sr);
        self.dynamics.set_sample_rate(self.sr);
        self.eq.set_sample_rate(self.sr);
        self.output_trim_sm.set_time(12.0, self.sr);
        self.out_dc_l.set_sample_rate(self.sr);
        self.out_dc_r.set_sample_rate(self.sr);
    }

    /// Clear all filter, envelope, and DC-blocker state.
    pub fn reset(&mut self) {
        self.hpf_l.reset();
        self.hpf_r.reset();
        self.wear.reset();
        self.drive_dc_l.reset();
        self.drive_dc_r.reset();
        self.dynamics.reset();
        self.eq.reset();
        self.output_trim_sm.snap(db_to_lin(self.output_trim_db));
        self.out_dc_l.reset();
        self.out_dc_r.reset();
    }

    #[inline]
    fn update_hpf(&mut self) {
        self.hpf_l
            .set_params(BiquadKind::HighPass, self.hpf_hz, FRAC_1_SQRT_2, 0.0, self.sr);
        self.hpf_r
            .set_params(BiquadKind::HighPass, self.hpf_hz, FRAC_1_SQRT_2, 0.0, self.sr);
    }

    // --- Stage 1: Input HPF ---

    /// Enable or disable the 12 dB/oct Butterworth input HPF.
    pub fn set_hpf_enabled(&mut self, enabled: bool) {
        self.hpf_enabled = enabled;
    }

    pub fn hpf_enabled(&self) -> bool {
        self.hpf_enabled
    }

    /// Set input HPF cutoff frequency in Hz (clamped to `20.0..=300.0` Hz).
    pub fn set_hpf_hz(&mut self, hz: f32) {
        self.hpf_hz = sanitize(hz, 80.0).clamp(HPF_MIN_HZ, HPF_MAX_HZ);
        self.update_hpf();
    }

    pub fn hpf_hz(&self) -> f32 {
        self.hpf_hz
    }

    // --- Stage 2: Console / Tape Drive ---

    /// Set console / tape drive amount (`0.0..=1.0`).
    /// Configures even-harmonic DC-blocked [`AnalogWear`] + console saturation.
    pub fn set_console_drive(&mut self, drive: f32) {
        let d = sanitize(drive, 0.0).clamp(0.0, 1.0);
        self.console_drive = d;
        self.wear.amount = d;
        self.wear.tube_age = d;
        self.wear.oxide = d * 0.35;
        self.wear.drift = d * 0.2;
        self.wear.noise = 0.0;
    }

    pub fn console_drive(&self) -> f32 {
        self.console_drive
    }

    // --- Stage 3: Channel Dynamics ---

    /// Enable or disable the channel dynamics section.
    pub fn set_comp_enabled(&mut self, enabled: bool) {
        self.comp_enabled = enabled;
        self.dynamics.set_bypassed(!enabled);
    }

    pub fn comp_enabled(&self) -> bool {
        self.comp_enabled
    }

    /// Select 1-knob compressor topology (`VcaGlue` / `Fet1176` / `OptoLa2a`).
    pub fn set_comp_mode(&mut self, mode: ProChannelCompMode) {
        self.comp_mode = mode;
        self.dynamics.set_control("mode", mode.to_topology().to_norm());
    }

    pub fn comp_mode(&self) -> ProChannelCompMode {
        self.comp_mode
    }

    /// Set compressor threshold in dB (`-48.0..=0.0`).
    pub fn set_comp_threshold_db(&mut self, db: f32) {
        self.comp_thresh_db = sanitize(db, -18.0).clamp(-48.0, 0.0);
        self.dynamics
            .set_control("threshold", thresh_db_to_norm(self.comp_thresh_db));
    }

    pub fn comp_threshold_db(&self) -> f32 {
        self.comp_thresh_db
    }

    /// Set compressor ratio (`1.5..=20.0`).
    pub fn set_comp_ratio(&mut self, ratio: f32) {
        self.comp_ratio = sanitize(ratio, 4.0).clamp(1.5, 20.0);
        self.dynamics
            .set_control("ratio", ratio_to_norm(self.comp_ratio));
    }

    pub fn comp_ratio(&self) -> f32 {
        self.comp_ratio
    }

    /// Set parallel compression mix (`0.0..=1.0`, `1.0` = 100% wet).
    pub fn set_comp_mix(&mut self, mix: f32) {
        self.comp_mix = sanitize(mix, 1.0).clamp(0.0, 1.0);
        self.dynamics.set_control("mix", self.comp_mix);
    }

    pub fn comp_mix(&self) -> f32 {
        self.comp_mix
    }

    /// Returns the last block's peak gain reduction in dB `(left, right)` (`<= 0.0`).
    pub fn last_gr_db(&self) -> (f32, f32) {
        if self.bypass || !self.comp_enabled {
            (0.0, 0.0)
        } else {
            self.dynamics.last_gr_db()
        }
    }

    /// Direct read-only access to the underlying [`StudioCompressor`].
    pub fn dynamics(&self) -> &StudioCompressor {
        &self.dynamics
    }

    /// Direct mutable access to the underlying [`StudioCompressor`].
    pub fn dynamics_mut(&mut self) -> &mut StudioCompressor {
        &mut self.dynamics
    }

    // --- Stage 4: Console EQ ---

    /// Enable or disable the console EQ section.
    pub fn set_eq_enabled(&mut self, enabled: bool) {
        self.eq_enabled = enabled;
        self.eq.set_bypassed(!enabled);
    }

    pub fn eq_enabled(&self) -> bool {
        self.eq_enabled
    }

    /// Select console EQ voicing (`Clean` / `PultecTube` / `IronInductor`).
    pub fn set_eq_voicing(&mut self, voicing: EqVoicing) {
        self.eq_voicing = voicing;
        self.eq.set_control("voicing", voicing.to_norm());
    }

    pub fn eq_voicing(&self) -> EqVoicing {
        self.eq_voicing
    }

    /// Pass-through to [`DynamicEq::match_spectral_profile`] for 1-click Reference Match EQ.
    pub fn match_spectral_profile(
        &mut self,
        source_db: &[f32; NUM_BANDS],
        target_db: &[f32; NUM_BANDS],
        strength: f32,
    ) {
        self.eq
            .match_spectral_profile(source_db, target_db, strength);
    }

    /// Pass-through to [`DynamicEq::set_band_param`].
    pub fn set_eq_band_param(&mut self, band: usize, field: &str, norm: f32) -> bool {
        self.eq.set_band_param(band, field, norm)
    }

    /// Direct read-only access to the underlying [`DynamicEq`].
    pub fn eq(&self) -> &DynamicEq {
        &self.eq
    }

    /// Direct mutable access to the underlying [`DynamicEq`].
    pub fn eq_mut(&mut self) -> &mut DynamicEq {
        &mut self.eq
    }

    // --- Stage 5: Output Trim & Bypass ---

    /// Set output trim gain in dB (`-24.0..=24.0`).
    pub fn set_output_trim_db(&mut self, db: f32) {
        self.output_trim_db = sanitize(db, 0.0).clamp(-24.0, 24.0);
        self.output_trim_sm.set_target(db_to_lin(self.output_trim_db));
    }

    pub fn output_trim_db(&self) -> f32 {
        self.output_trim_db
    }

    /// Enable or disable hard bit-identical bypass.
    pub fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    pub fn bypassed(&self) -> bool {
        self.bypass
    }

    /// Process a stereo buffer in-place with strictly zero heap allocations.
    ///
    /// When bypassed, returns immediately without modifying `l` or `r` (bit-identical).
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        if n == 0 || self.bypass {
            return;
        }
        let l = &mut l[..n];
        let r = &mut r[..n];

        // 1. Input 12 dB/oct Butterworth HPF (20–300 Hz)
        if self.hpf_enabled {
            for i in 0..n {
                l[i] = self.hpf_l.tick(l[i]);
                r[i] = self.hpf_r.tick(r[i]);
            }
        }

        // 2. Console / Tape Drive (AnalogWear even-harmonic + DC-blocked console saturation)
        if self.console_drive > 1e-6 {
            self.wear.process(l, r);

            let d = self.console_drive;
            let pre_gain = 1.0 + d * 1.75;
            let inv_gain = 1.0 / pre_gain;
            let even_bias = d * 0.06;
            for i in 0..n {
                let xl = l[i].clamp(-4.0, 4.0);
                let xr = r[i].clamp(-4.0, 4.0);
                let sat_l = fast_tanh(xl * pre_gain + even_bias * xl * xl) * inv_gain;
                let sat_r = fast_tanh(xr * pre_gain + even_bias * xr * xr) * inv_gain;
                l[i] = self.drive_dc_l.tick(sat_l);
                r[i] = self.drive_dc_r.tick(sat_r);
            }
        }

        // 3. Channel Dynamics
        if self.comp_enabled {
            self.dynamics.process(l, r);
        }

        // 4. Console EQ
        if self.eq_enabled {
            self.eq.process(l, r);
        }

        // 5. Output Trim & Final DC Blocker (< -75 dBFS DC guarantee)
        for i in 0..n {
            let trim = self.output_trim_sm.next();
            let ol = self.out_dc_l.tick(l[i] * trim);
            let or = self.out_dc_r.tick(r[i] * trim);
            l[i] = if ol.is_finite() { ol } else { 0.0 };
            r[i] = if or.is_finite() { or } else { 0.0 };
        }
    }
}

impl VoltEffect for ProChannel {
    fn id(&self) -> &'static str {
        "prochannel"
    }

    fn name(&self) -> &'static str {
        "ProChannel Strip"
    }

    fn family(&self) -> &'static str {
        "Console"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = sanitize(norm, 0.0).clamp(0.0, 1.0);
        match id {
            "hpf_on" => self.set_hpf_enabled(v >= 0.5),
            "hpf_freq" => self.set_hpf_hz(norm_to_hpf_hz(v)),
            "drive" => self.set_console_drive(v),
            "comp_on" => self.set_comp_enabled(v >= 0.5),
            "comp_mode" => self.set_comp_mode(ProChannelCompMode::from_norm(v)),
            "comp_thresh" => self.set_comp_threshold_db(norm_to_thresh_db(v)),
            "comp_ratio" => self.set_comp_ratio(norm_to_ratio(v)),
            "comp_mix" => self.set_comp_mix(v),
            "eq_on" => self.set_eq_enabled(v >= 0.5),
            "eq_voicing" => self.set_eq_voicing(EqVoicing::from_norm(v)),
            "output_trim" => self.set_output_trim_db(norm_to_trim_db(v)),
            "bypass" => self.set_bypassed(v >= 0.5),
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "hpf_on" => Some(if self.hpf_enabled { 1.0 } else { 0.0 }),
            "hpf_freq" => Some(hpf_hz_to_norm(self.hpf_hz)),
            "drive" => Some(self.console_drive),
            "comp_on" => Some(if self.comp_enabled { 1.0 } else { 0.0 }),
            "comp_mode" => Some(self.comp_mode.to_norm()),
            "comp_thresh" => Some(thresh_db_to_norm(self.comp_thresh_db)),
            "comp_ratio" => Some(ratio_to_norm(self.comp_ratio)),
            "comp_mix" => Some(self.comp_mix),
            "eq_on" => Some(if self.eq_enabled { 1.0 } else { 0.0 }),
            "eq_voicing" => Some(self.eq_voicing.to_norm()),
            "output_trim" => Some(trim_db_to_norm(self.output_trim_db)),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        ProChannel::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        ProChannel::reset(self);
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        ProChannel::process(self, left, right);
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measure_dc_dbfs(buf: &[f32]) -> f64 {
        let mean = (buf.iter().map(|&x| x as f64).sum::<f64>() / buf.len().max(1) as f64).abs();
        20.0 * mean.max(1e-12).log10()
    }

    #[test]
    fn bypass_is_bit_identical() {
        let mut pc = ProChannel::new(48000.0);
        pc.set_hpf_enabled(true);
        pc.set_hpf_hz(150.0);
        pc.set_console_drive(0.85);
        pc.set_comp_mode(ProChannelCompMode::Fet1176);
        pc.set_comp_threshold_db(-24.0);
        pc.set_comp_ratio(8.0);
        pc.set_eq_voicing(EqVoicing::PultecTube);
        pc.set_output_trim_db(6.0);
        pc.set_bypassed(true);

        let orig_l: Vec<f32> = (0..512)
            .map(|i| (i as f32 * 0.17).sin() * 0.6 + (i as f32 * 0.03).cos() * 0.2)
            .collect();
        let orig_r: Vec<f32> = (0..512)
            .map(|i| (i as f32 * 0.11).cos() * 0.5 - (i as f32 * 0.07).sin() * 0.25)
            .collect();
        let mut l = orig_l.clone();
        let mut r = orig_r.clone();

        pc.process(&mut l, &mut r);

        for i in 0..512 {
            assert_eq!(l[i].to_bits(), orig_l[i].to_bits(), "L sample {i} differs in bypass");
            assert_eq!(r[i].to_bits(), orig_r[i].to_bits(), "R sample {i} differs in bypass");
        }
    }

    #[test]
    fn drive_dynamics_eq_finite_bounded_and_low_dc() {
        let sr = 48000.0_f32;
        let n = 48000usize; // 1.0 s so DC blockers settle completely

        for &voicing in &[EqVoicing::Clean, EqVoicing::PultecTube, EqVoicing::IronInductor] {
            let mut pc = ProChannel::new(sr);
            pc.set_hpf_enabled(true);
            pc.set_hpf_hz(80.0);
            pc.set_console_drive(0.8);
            pc.set_comp_mode(ProChannelCompMode::VcaGlue);
            pc.set_comp_threshold_db(-18.0);
            pc.set_comp_ratio(4.0);
            pc.set_comp_mix(0.85);
            pc.set_eq_voicing(voicing);
            pc.set_eq_band_param(1, "gain", 0.65);
            pc.set_eq_band_param(5, "gain", 0.6);
            pc.set_output_trim_db(0.0);

            // Multi-tone stereo test signal (120 Hz + 1 kHz + 4.5 kHz)
            let mut l: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr;
                    0.35 * (core::f32::consts::TAU * 120.0 * t).sin()
                        + 0.30 * (core::f32::consts::TAU * 1000.0 * t).sin()
                        + 0.15 * (core::f32::consts::TAU * 4500.0 * t).sin()
                })
                .collect();
            let mut r: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr;
                    0.35 * (core::f32::consts::TAU * 120.0 * t).cos()
                        + 0.30 * (core::f32::consts::TAU * 1000.0 * t).sin()
                        + 0.15 * (core::f32::consts::TAU * 4500.0 * t).cos()
                })
                .collect();

            // Process in realistic 128-frame DAW blocks
            for chunk in (0..n).step_by(128) {
                let end = (chunk + 128).min(n);
                pc.process(&mut l[chunk..end], &mut r[chunk..end]);
            }

            let mut peak = 0.0_f32;
            for i in 0..n {
                assert!(l[i].is_finite(), "non-finite L at {i} for voicing {voicing:?}");
                assert!(r[i].is_finite(), "non-finite R at {i} for voicing {voicing:?}");
                peak = peak.max(l[i].abs()).max(r[i].abs());
            }
            assert!(
                peak > 0.05 && peak < 4.0,
                "output must be active and bounded for {voicing:?}, got peak={peak}"
            );

            // Check steady-state DC over second half
            let dc_l = measure_dc_dbfs(&l[n / 2..]);
            let dc_r = measure_dc_dbfs(&r[n / 2..]);
            assert!(
                dc_l < -75.0 && dc_r < -75.0,
                "DC offset must be < -75 dBFS for {voicing:?}, got L={dc_l:.2} dBFS, R={dc_r:.2} dBFS"
            );
        }
    }

    #[test]
    fn all_comp_modes_work_cleanly() {
        let sr = 48000.0_f32;
        let n = 12000usize; // 250 ms

        for &mode in &[
            ProChannelCompMode::VcaGlue,
            ProChannelCompMode::Fet1176,
            ProChannelCompMode::OptoLa2a,
        ] {
            let mut pc = ProChannel::new(sr);
            pc.set_comp_mode(mode);
            pc.set_comp_threshold_db(-24.0);
            pc.set_comp_ratio(6.0);
            pc.set_comp_mix(1.0);
            pc.set_console_drive(0.25);

            let mut l: Vec<f32> = (0..n)
                .map(|i| (core::f32::consts::TAU * 440.0 * i as f32 / sr).sin() * 0.7)
                .collect();
            let mut r = l.clone();

            for chunk in (0..n).step_by(128) {
                let end = (chunk + 128).min(n);
                pc.process(&mut l[chunk..end], &mut r[chunk..end]);
            }

            let (gr_l, gr_r) = pc.last_gr_db();
            assert!(
                gr_l < -0.5 && gr_r < -0.5,
                "mode {mode:?} should apply measurable GR, got ({gr_l}, {gr_r})"
            );
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 2.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 2.0));
            let dc = measure_dc_dbfs(&l[n / 2..]);
            assert!(
                dc < -75.0,
                "mode {mode:?} DC must be < -75 dBFS, got {dc:.2} dBFS"
            );
        }
    }

    #[test]
    fn hpf_attenuates_sub_bass_and_match_eq_passthrough_works() {
        let sr = 48000.0_f32;
        let n = 8192usize;

        // 1. Verify 250 Hz 12 dB/oct Butterworth HPF strongly attenuates 30 Hz
        let mut pc = ProChannel::new(sr);
        pc.set_comp_enabled(false);
        pc.set_eq_enabled(false);
        pc.set_hpf_enabled(true);
        pc.set_hpf_hz(250.0);

        let mut lo_l: Vec<f32> = (0..n)
            .map(|i| (core::f32::consts::TAU * 30.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut lo_r = lo_l.clone();
        pc.process(&mut lo_l, &mut lo_r);
        let lo_rms = (lo_l[n / 2..].iter().map(|&x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();

        pc.reset();
        let mut hi_l: Vec<f32> = (0..n)
            .map(|i| (core::f32::consts::TAU * 1000.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut hi_r = hi_l.clone();
        pc.process(&mut hi_l, &mut hi_r);
        let hi_rms = (hi_l[n / 2..].iter().map(|&x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();

        assert!(
            lo_rms < hi_rms * 0.05,
            "250 Hz 12 dB/oct HPF should strongly attenuate 30 Hz: lo_rms={lo_rms}, hi_rms={hi_rms}"
        );

        // 2. Verify match_spectral_profile pass-through
        pc.set_hpf_enabled(false);
        pc.set_eq_enabled(true);
        let src = [-12.0, -10.0, -8.0, -8.0, -9.0, -10.0, -14.0, -18.0];
        let tgt = [-6.0, -10.0, -10.0, -8.0, -8.0, -8.0, -8.0, -10.0];
        pc.match_spectral_profile(&src, &tgt, 1.0);
        let mut curve = [0.0_f32; 64];
        pc.eq().fill_response_curve(&mut curve);
        assert!(curve.iter().all(|x| x.is_finite()));
        assert!(
            curve.iter().map(|x| x.abs()).fold(0.0_f32, f32::max) > 1.0,
            "match_spectral_profile should shape EQ curve"
        );
    }
}
