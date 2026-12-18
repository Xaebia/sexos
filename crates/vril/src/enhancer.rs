//! Clean-room Phase-Aligned Harmonic Contour (`SonicContour`) & Dual-Engine Morphing Delay (`MorphDelay`).
//!
//! Pure zero-dependency Rust DSP with zero heap allocations in `process()`.
//! Licensed under GPL-3.0-or-later.

use core::f32::consts::PI;

use crate::dsp::{fast_tanh, flush_denormal, OnePole, Smoother};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

// ============================================================================
// 1. SonicContour — 3-Band Phase-Aligned Harmonic & Bass Contour Processor
// ============================================================================

const CONTOUR_CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("lo_contour", "Lo Contour", ControlGroup::Eq, 0.35, false, ""),
    ControlSpec::new("process", "Process", ControlGroup::Eq, 0.45, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Global, 1.0, false, "%"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[derive(Debug, Clone)]
struct ContourChannel {
    lp_180: OnePole,
    hp_2k6: OnePole,
    ap_state: f32,
    vca_hp_240: OnePole,
    sum_lp_31k: OnePole,
    env: f32,
}

impl ContourChannel {
    fn new(sr: f32) -> Self {
        let mut ch = Self {
            lp_180: OnePole::new(),
            hp_2k6: OnePole::new(),
            ap_state: 0.0,
            vca_hp_240: OnePole::new(),
            sum_lp_31k: OnePole::new(),
            env: 0.0,
        };
        ch.set_sample_rate(sr);
        ch
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let s = sr.max(8000.0);
        self.lp_180.set(180.0, s);
        self.hp_2k6.set(2600.0, s);
        self.vca_hp_240.set(240.0, s);
        self.sum_lp_31k.set(31_000.0_f32.min(s * 0.45), s);
    }

    fn reset(&mut self) {
        self.lp_180.reset();
        self.hp_2k6.reset();
        self.ap_state = 0.0;
        self.vca_hp_240.reset();
        self.sum_lp_31k.reset();
        self.env = 0.0;
    }
}

/// 3-band phase-aligned harmonic & bass contour processor (XR-1071 / 362 clean-room topology).
pub struct SonicContour {
    sr: f32,
    lo_contour: f32,
    process: f32,
    mix: f32,
    bypass: bool,
    lo_sm: Smoother,
    proc_sm: Smoother,
    mix_sm: Smoother,
    atk_c: f32,
    rel_c: f32,
    ap_coeff: f32,
    ch: [ContourChannel; 2],
}

impl Default for SonicContour {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SonicContour {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut s = Self {
            sr,
            lo_contour: 0.35,
            process: 0.45,
            mix: 1.0,
            bypass: false,
            lo_sm: Smoother::new(0.35, 15.0, sr),
            proc_sm: Smoother::new(0.45, 15.0, sr),
            mix_sm: Smoother::new(1.0, 15.0, sr),
            atk_c: 0.0,
            rel_c: 0.0,
            ap_coeff: 0.0,
            ch: [ContourChannel::new(sr), ContourChannel::new(sr)],
        };
        s.update_coeffs();
        s
    }

    fn update_coeffs(&mut self) {
        let sr = self.sr.max(8000.0);
        // 100 us attack, 500 ms (50 dB) recovery
        self.atk_c = (-1.0 / (0.0001 * sr)).exp();
        self.rel_c = (-5.756 / (0.500 * sr)).exp();
        // First-order all-pass centered near ~1.1 kHz for phase alignment
        let w = (PI * 1100.0 / sr).tan();
        self.ap_coeff = (1.0 - w) / (1.0 + w);
    }

    /// Directly set Lo Contour (0..1) and Process (0..1).
    pub fn set_contour(&mut self, lo_contour: f32, process: f32) {
        self.lo_contour = lo_contour.clamp(0.0, 1.0);
        self.process = process.clamp(0.0, 1.0);
        self.lo_sm.set_target(self.lo_contour);
        self.proc_sm.set_target(self.process);
    }
}

impl VoltEffect for SonicContour {
    fn id(&self) -> &'static str {
        "sonic_contour"
    }

    fn name(&self) -> &'static str {
        "Sonic Contour"
    }

    fn family(&self) -> &'static str {
        "Enhancer"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTOUR_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "lo_contour" => {
                self.lo_contour = v;
                self.lo_sm.set_target(v);
                true
            }
            "process" => {
                self.process = v;
                self.proc_sm.set_target(v);
                true
            }
            "mix" => {
                self.mix = v;
                self.mix_sm.set_target(v);
                true
            }
            "bypass" => {
                self.bypass = v >= 0.5;
                true
            }
            _ => false,
        }
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "lo_contour" => Some(self.lo_contour),
            "process" => Some(self.process),
            "mix" => Some(self.mix),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.lo_sm.set_time(15.0, self.sr);
        self.proc_sm.set_time(15.0, self.sr);
        self.mix_sm.set_time(15.0, self.sr);
        self.update_coeffs();
        for c in &mut self.ch {
            c.set_sample_rate(self.sr);
        }
    }

    fn reset(&mut self) {
        for c in &mut self.ch {
            c.reset();
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let atk_c = self.atk_c;
        let rel_c = self.rel_c;
        let ap_c = self.ap_coeff;
        // -65 dBV floor (~5.62e-4)
        const FLOOR: f32 = 5.623_413e-4;

        for i in 0..n {
            let lo = self.lo_sm.next();
            let proc_amt = self.proc_sm.next();
            let mix = self.mix_sm.next();

            let dry_l = left[i];
            let dry_r = right[i];

            for (ch_idx, dry) in [dry_l, dry_r].iter().enumerate() {
                let c = &mut self.ch[ch_idx];
                let x = *dry;

                // Full-wave peak detector
                let abs_x = x.abs();
                let coeff = if abs_x > c.env { atk_c } else { rel_c };
                c.env = flush_denormal(coeff * c.env + (1.0 - coeff) * abs_x);

                // Program-dependent HF contour law
                let det_law = if c.env > FLOOR {
                    let r = c.env / FLOOR;
                    (1.0 - r.powf(-0.57906)).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Phase-aligning 1st-order all-pass + 3-band split
                let ap = ap_c * x + c.ap_state;
                c.ap_state = flush_denormal(x - ap_c * ap);

                let low = c.lp_180.lp(x);
                let high = c.hp_2k6.hp(ap);
                // Mid + phase-aligned base sum (normalized to unity at 0/0)
                let base_sum = 0.29 * low + 0.29 * high + 0.42 * x;

                // Dynamic HF VCA + Lo Contour bass boost
                let hf_boost = c.vca_hp_240.hp(high) * (1.85 * proc_amt * det_law);
                let bass_boost = low * (1.15 * lo);

                let wet = fast_tanh(c.sum_lp_31k.lp(base_sum + hf_boost + bass_boost) * 0.95) / 0.95;
                let out = x + mix * (wet - x);
                if ch_idx == 0 {
                    left[i] = out;
                } else {
                    right[i] = out;
                }
            }
        }
    }
}

// ============================================================================
// 2. MorphDelay — Dual-Engine Morphing Delay & Modulator (Vortex Topology)
// ============================================================================

const MORPH_BUF_LEN: usize = 65_536; // >1.36 s at 48 kHz
const MORPH_BUF_MASK: usize = MORPH_BUF_LEN - 1;

const MORPH_CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("morph", "Morph A/B", ControlGroup::Modulation, 0.0, false, ""),
    ControlSpec::new("time_a", "Time A", ControlGroup::Space, 0.25, false, "ms"),
    ControlSpec::new("time_b", "Time B", ControlGroup::Space, 0.55, false, "ms"),
    ControlSpec::new("feedback", "Feedback", ControlGroup::Space, 0.42, false, "%"),
    ControlSpec::new("mod_rate", "Mod Rate", ControlGroup::Modulation, 0.30, false, "Hz"),
    ControlSpec::new("mod_depth", "Mod Depth", ControlGroup::Modulation, 0.35, false, ""),
    ControlSpec::new("auto_morph", "Auto Morph", ControlGroup::Modulation, 0.0, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Global, 0.40, false, "%"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Dual-engine morphing delay & modulator (clean-room Lexicon Vortex topology).
pub struct MorphDelay {
    sr: f32,
    morph: f32,
    time_a: f32,
    time_b: f32,
    feedback: f32,
    mod_rate: f32,
    mod_depth: f32,
    auto_morph: f32,
    mix: f32,
    bypass: bool,
    morph_sm: Smoother,
    mix_sm: Smoother,
    buf_l: [f32; MORPH_BUF_LEN],
    buf_r: [f32; MORPH_BUF_LEN],
    write_idx: usize,
    lfo_phase: f32,
    morph_phase: f32,
    damp_l: f32,
    damp_r: f32,
}

impl Default for MorphDelay {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MorphDelay {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sr,
            morph: 0.0,
            time_a: 0.25,
            time_b: 0.55,
            feedback: 0.42,
            mod_rate: 0.30,
            mod_depth: 0.35,
            auto_morph: 0.0,
            mix: 0.40,
            bypass: false,
            morph_sm: Smoother::new(0.0, 20.0, sr),
            mix_sm: Smoother::new(0.40, 15.0, sr),
            buf_l: [0.0; MORPH_BUF_LEN],
            buf_r: [0.0; MORPH_BUF_LEN],
            write_idx: 0,
            lfo_phase: 0.0,
            morph_phase: 0.0,
            damp_l: 0.0,
            damp_r: 0.0,
        }
    }

    #[inline]
    fn read_interp(buf: &[f32; MORPH_BUF_LEN], write_idx: usize, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (MORPH_BUF_LEN - 4) as f32);
        let d_int = d as usize;
        let frac = d - d_int as f32;
        let idx0 = write_idx.wrapping_sub(d_int) & MORPH_BUF_MASK;
        let idx1 = idx0.wrapping_sub(1) & MORPH_BUF_MASK;
        buf[idx0] + frac * (buf[idx1] - buf[idx0])
    }
}

impl VoltEffect for MorphDelay {
    fn id(&self) -> &'static str {
        "morph_delay"
    }

    fn name(&self) -> &'static str {
        "Morph Delay"
    }

    fn family(&self) -> &'static str {
        "Modulation / Delay"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        MORPH_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "morph" => {
                self.morph = v;
                self.morph_sm.set_target(v);
                true
            }
            "time_a" => {
                self.time_a = v;
                true
            }
            "time_b" => {
                self.time_b = v;
                true
            }
            "feedback" => {
                self.feedback = v;
                true
            }
            "mod_rate" => {
                self.mod_rate = v;
                true
            }
            "mod_depth" => {
                self.mod_depth = v;
                true
            }
            "auto_morph" => {
                self.auto_morph = v;
                true
            }
            "mix" => {
                self.mix = v;
                self.mix_sm.set_target(v);
                true
            }
            "bypass" => {
                self.bypass = v >= 0.5;
                true
            }
            _ => false,
        }
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "morph" => Some(self.morph),
            "time_a" => Some(self.time_a),
            "time_b" => Some(self.time_b),
            "feedback" => Some(self.feedback),
            "mod_rate" => Some(self.mod_rate),
            "mod_depth" => Some(self.mod_depth),
            "auto_morph" => Some(self.auto_morph),
            "mix" => Some(self.mix),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.morph_sm.set_time(20.0, self.sr);
        self.mix_sm.set_time(15.0, self.sr);
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lfo_phase = 0.0;
        self.morph_phase = 0.0;
        self.damp_l = 0.0;
        self.damp_r = 0.0;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let sr = self.sr;
        let lfo_inc = (0.1 + self.mod_rate * 5.9) / sr;
        let morph_inc = (0.05 + self.auto_morph * 1.45) / sr;
        let fb = (self.feedback * 0.88).clamp(0.0, 0.88);

        let ms_a = 8.0 + self.time_a * 480.0;
        let ms_b = 12.0 + self.time_b * 620.0;
        let base_samp_a = ms_a * 0.001 * sr;
        let base_samp_b = ms_b * 0.001 * sr;
        let mod_samp = self.mod_depth * 0.004 * sr;

        for i in 0..n {
            self.lfo_phase = (self.lfo_phase + lfo_inc).fract();
            self.morph_phase = (self.morph_phase + morph_inc).fract();

            let lfo_l = (self.lfo_phase * 2.0 * PI).sin();
            let lfo_r = ((self.lfo_phase + 0.25) * 2.0 * PI).sin();

            let auto_m = 0.5 + 0.5 * (self.morph_phase * 2.0 * PI).sin();
            let m_base = self.morph_sm.next();
            let m = (m_base * (1.0 - self.auto_morph) + auto_m * self.auto_morph).clamp(0.0, 1.0);
            let mix = self.mix_sm.next();

            // Engine A (stereo modulated delay) & Engine B (cross-coupled ping-pong/chorus)
            let tap_a_l = Self::read_interp(&self.buf_l, self.write_idx, base_samp_a + mod_samp * lfo_l);
            let tap_a_r = Self::read_interp(&self.buf_r, self.write_idx, base_samp_a + mod_samp * lfo_r);

            let tap_b_l = Self::read_interp(&self.buf_r, self.write_idx, base_samp_b - mod_samp * lfo_r);
            let tap_b_r = Self::read_interp(&self.buf_l, self.write_idx, base_samp_b * 1.15 + mod_samp * lfo_l);

            let wet_l = tap_a_l * (1.0 - m) + tap_b_l * m;
            let wet_r = tap_a_r * (1.0 - m) + tap_b_r * m;

            // Gentle HF damping + soft saturation in feedback loop
            self.damp_l = flush_denormal(self.damp_l * 0.35 + wet_l * 0.65);
            self.damp_r = flush_denormal(self.damp_r * 0.35 + wet_r * 0.65);

            self.buf_l[self.write_idx] = fast_tanh(left[i] + self.damp_l * fb);
            self.buf_r[self.write_idx] = fast_tanh(right[i] + self.damp_r * fb);
            self.write_idx = (self.write_idx + 1) & MORPH_BUF_MASK;

            left[i] = left[i] + mix * (wet_l - left[i]);
            right[i] = right[i] + mix * (wet_r - right[i]);
        }
    }
}

// ============================================================================
// 3. QuadraMultiFx — 4-Block Multi-FX + Preamp (QuadraVerb / GT Clean-Room)
// ============================================================================

const QUADRA_BUF_LEN: usize = 32_768;
const QUADRA_BUF_MASK: usize = QUADRA_BUF_LEN - 1;

const QUADRA_CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("drive", "Preamp Drive", ControlGroup::Pedal, 0.20, false, ""),
    ControlSpec::new("eq_tilt", "EQ Tilt", ControlGroup::Eq, 0.50, false, ""),
    ControlSpec::new("chorus", "Chorus Depth", ControlGroup::Modulation, 0.35, false, ""),
    ControlSpec::new("delay_time", "Delay Time", ControlGroup::Space, 0.32, false, "ms"),
    ControlSpec::new("delay_fb", "Delay Feedback", ControlGroup::Space, 0.38, false, "%"),
    ControlSpec::new("reverb", "Reverb Mix", ControlGroup::Space, 0.30, false, "%"),
    ControlSpec::new("mix", "Master Mix", ControlGroup::Global, 0.65, false, "%"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// 4-block multi-effects processor (Preamp/EQ -> Chorus -> Delay -> Reverb).
pub struct QuadraMultiFx {
    sr: f32,
    drive: f32,
    eq_tilt: f32,
    chorus: f32,
    delay_time: f32,
    delay_fb: f32,
    reverb: f32,
    mix: f32,
    bypass: bool,
    del_l: [f32; QUADRA_BUF_LEN],
    del_r: [f32; QUADRA_BUF_LEN],
    rev_buf: [[f32; 2048]; 4],
    w_idx: usize,
    rev_idx: [usize; 4],
    lfo_phase: f32,
    tilt_lp: OnePole,
}

impl Default for QuadraMultiFx {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl QuadraMultiFx {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut tilt_lp = OnePole::new();
        tilt_lp.set(900.0, sr);
        Self {
            sr,
            drive: 0.20,
            eq_tilt: 0.50,
            chorus: 0.35,
            delay_time: 0.32,
            delay_fb: 0.38,
            reverb: 0.30,
            mix: 0.65,
            bypass: false,
            del_l: [0.0; QUADRA_BUF_LEN],
            del_r: [0.0; QUADRA_BUF_LEN],
            rev_buf: [[0.0; 2048]; 4],
            w_idx: 0,
            rev_idx: [0; 4],
            lfo_phase: 0.0,
            tilt_lp,
        }
    }
}

impl VoltEffect for QuadraMultiFx {
    fn id(&self) -> &'static str { "quadra_multifx" }
    fn name(&self) -> &'static str { "Quadra Multi-FX" }
    fn family(&self) -> &'static str { "Multi-FX" }
    fn controls(&self) -> &'static [ControlSpec] { QUADRA_CONTROLS }
    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "drive" => { self.drive = v; true }
            "eq_tilt" => { self.eq_tilt = v; true }
            "chorus" => { self.chorus = v; true }
            "delay_time" => { self.delay_time = v; true }
            "delay_fb" => { self.delay_fb = v; true }
            "reverb" => { self.reverb = v; true }
            "mix" => { self.mix = v; true }
            "bypass" => { self.bypass = v >= 0.5; true }
            _ => false,
        }
    }
    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "drive" => Some(self.drive),
            "eq_tilt" => Some(self.eq_tilt),
            "chorus" => Some(self.chorus),
            "delay_time" => Some(self.delay_time),
            "delay_fb" => Some(self.delay_fb),
            "reverb" => Some(self.reverb),
            "mix" => Some(self.mix),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.tilt_lp.set(900.0, self.sr);
    }
    fn reset(&mut self) {
        self.del_l.fill(0.0);
        self.del_r.fill(0.0);
        for b in &mut self.rev_buf { b.fill(0.0); }
        self.w_idx = 0;
        self.rev_idx = [0; 4];
        self.lfo_phase = 0.0;
        self.tilt_lp.reset();
    }
    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass { return; }
        let n = left.len().min(right.len());
        let sr = self.sr;
        let drv = 1.0 + self.drive * 4.5;
        let tilt = (self.eq_tilt - 0.5) * 1.4;
        let del_samps = ((15.0 + self.delay_time * 420.0) * 0.001 * sr).clamp(8.0, (QUADRA_BUF_LEN - 16) as f32) as usize;
        let fb = (self.delay_fb * 0.82).clamp(0.0, 0.82);
        let lfo_inc = 0.85 / sr;
        const REV_LEN: [usize; 4] = [1117, 1361, 1619, 1933];

        for i in 0..n {
            self.lfo_phase = (self.lfo_phase + lfo_inc).fract();
            let lfo = (self.lfo_phase * 2.0 * PI).sin();
            // Block 1: Preamp + Tilt EQ
            let pre_l = fast_tanh(left[i] * drv) / drv.sqrt();
            let pre_r = fast_tanh(right[i] * drv) / drv.sqrt();
            let lp = self.tilt_lp.lp(0.5 * (pre_l + pre_r));
            let eq_l = pre_l + tilt * (pre_l - 2.0 * lp);
            let eq_r = pre_r + tilt * (pre_r - 2.0 * lp);

            // Block 2 & 3: Modulated Chorus + Stereo Delay
            let r_idx_l = self.w_idx.wrapping_sub(del_samps) & QUADRA_BUF_MASK;
            let ch_off = ((0.006 + self.chorus * 0.008 * (0.5 + 0.5 * lfo)) * sr) as usize;
            let ch_idx = self.w_idx.wrapping_sub(ch_off.max(2)) & QUADRA_BUF_MASK;
            let d_l = self.del_l[r_idx_l];
            let d_r = self.del_r[r_idx_l];
            let ch_sig = 0.5 * (self.del_l[ch_idx] + self.del_r[ch_idx]) * self.chorus;
            self.del_l[self.w_idx] = fast_tanh(eq_l + d_r * fb);
            self.del_r[self.w_idx] = fast_tanh(eq_r + d_l * fb);
            self.w_idx = (self.w_idx + 1) & QUADRA_BUF_MASK;

            // Block 4: 4-Tank FDN Reverb
            let r_in = 0.5 * (eq_l + eq_r + d_l + d_r);
            let mut rev_sum = 0.0_f32;
            for t in 0..4 {
                let len = REV_LEN[t];
                let idx = self.rev_idx[t];
                let tap = self.rev_buf[t][idx];
                self.rev_buf[t][idx] = flush_denormal(r_in * 0.25 + tap * 0.68);
                self.rev_idx[t] = if idx + 1 >= len { 0 } else { idx + 1 };
                rev_sum += if t % 2 == 0 { tap } else { -tap };
            }

            let wet_l = eq_l + ch_sig + d_l * 0.55 + rev_sum * self.reverb * 0.45;
            let wet_r = eq_r - ch_sig + d_r * 0.55 + rev_sum * self.reverb * 0.45;
            left[i] = left[i] + self.mix * (wet_l - left[i]);
            right[i] = right[i] + self.mix * (wet_r - right[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sonic_contour_processes_audio_and_bypasses() {
        let mut sc = SonicContour::new(48_000.0);
        sc.set_contour(0.8, 0.8);
        let mut l = [0.2_f32; 256];
        let mut r = [-0.2_f32; 256];
        for i in 0..256 {
            l[i] = (i as f32 * 0.1).sin() * 0.4;
            r[i] = (i as f32 * 0.23).sin() * 0.4;
        }
        sc.process(&mut l, &mut r);
        assert!(l.iter().all(|x| x.is_finite()));
        assert!(r.iter().all(|x| x.is_finite()));

        sc.set_control("bypass", 1.0);
        let orig = [0.123_f32; 16];
        let mut bl = orig;
        let mut br = orig;
        sc.process(&mut bl, &mut br);
        assert_eq!(bl, orig);
    }

    #[test]
    fn morph_delay_processes_and_morphs_cleanly() {
        let mut md = MorphDelay::new(48_000.0);
        md.set_control("time_a", 0.01);
        md.set_control("time_b", 0.02);
        md.set_control("morph", 0.5);
        md.set_control("auto_morph", 0.4);
        let mut l = vec![0.0_f32; 4096];
        let mut r = vec![0.0_f32; 4096];
        l[0] = 0.8;
        r[0] = -0.8;
        md.process(&mut l, &mut r);
        assert!(l.iter().all(|x| x.is_finite()));
        assert!(r.iter().all(|x| x.is_finite()));
        assert!(l[100..].iter().any(|&x| x.abs() > 1e-4));
    }
}
