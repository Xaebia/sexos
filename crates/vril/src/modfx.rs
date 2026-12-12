//! Circuit-modeled BBD Flanger (with Through-Zero Tape Flanger) and Multi-Mode Analog ModRack.
//! Zero external dependencies; zero heap allocations inside `process()`.

use core::f32::consts::{PI, TAU};

use crate::dsp::{
    fast_tanh, flush_denormal, Biquad, BiquadKind, DcBlocker, DelayLine, Smoother,
};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

/// Smooth triangle-sine hybrid LFO in [0.0, 1.0] for classic analog BBD sweep.
#[inline(always)]
fn analog_tri(phase_0_1: f32) -> f32 {
    let p = phase_0_1 - phase_0_1.floor();
    let tri = if p < 0.5 { 2.0 * p } else { 2.0 * (1.0 - p) };
    // Subtle sine rounding at turnarounds (like analog integrator op-amp LFO)
    let sine = 0.5 - 0.5 * (TAU * p).cos();
    0.7 * tri + 0.3 * sine
}

// ============================================================================
// 1. BbdFlanger — Dual 512-Stage BBD Stereo Flanger + Through-Zero Tape Mode
// ============================================================================

const FLANGER_CONTROLS: [ControlSpec; 10] = [
    ControlSpec::new("rate", "Rate", ControlGroup::Modulation, 0.25, false, "Hz"),
    ControlSpec::new("depth", "Depth", ControlGroup::Modulation, 0.65, false, ""),
    ControlSpec::new("manual", "Manual", ControlGroup::Modulation, 0.35, false, "ms"),
    ControlSpec::new("feedback", "Feedback", ControlGroup::Modulation, 0.72, true, ""),
    ControlSpec::new("stereo_width", "Stereo Width", ControlGroup::Modulation, 0.75, false, ""),
    ControlSpec::new("env_follow", "Env Follow", ControlGroup::Modulation, 0.0, false, ""),
    ControlSpec::new("tzf", "Through-Zero", ControlGroup::Modulation, 0.0, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Modulation, 0.50, false, ""),
    ControlSpec::new("grit", "Grit", ControlGroup::Modulation, 0.55, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Wet-path bandwidth of the BBD for a given grit amount.
/// grit 0 = bright studio rack (14 kHz), grit 1 = dark, gritty 70s stompbox (~4.2 kHz).
#[inline]
fn bbd_bandwidth_hz(grit: f32) -> f32 {
    14000.0 * (0.30_f32).powf(grit.clamp(0.0, 1.0))
}

/// Asymmetric BBD / input-buffer saturation: odd + even harmonics, unity small-signal gain.
#[inline(always)]
fn bbd_sat(x: f32, drive: f32, bias: f32) -> f32 {
    let y = fast_tanh(x * drive + bias) - fast_tanh(bias);
    y / drive
}

#[derive(Clone)]
struct FlangerChannel {
    bbd_delay: DelayLine,
    ref_delay: DelayLine,
    aa_filter: Biquad,
    recon_filter: Biquad,
    dc: DcBlocker,
    out_dc: DcBlocker,
    fb_state: f32,
    fb_damp: f32,
    /// NE570-style BBD compander fast RMS^2 states (pre-delay compressor & post-delay expander).
    comp_in_sq: f32,
    comp_out_sq: f32,
    rng: u32,
    bw_hz: f32,
    sr: f32,
}

impl FlangerChannel {
    fn new(sr: f32) -> Self {
        let max_samps = ((0.035 * sr.max(8000.0)) as usize).max(256);
        let mut ch = Self {
            bbd_delay: DelayLine::new(max_samps),
            ref_delay: DelayLine::new(max_samps),
            aa_filter: Biquad::bypass(),
            recon_filter: Biquad::bypass(),
            dc: DcBlocker::new(sr),
            out_dc: DcBlocker::new(sr),
            fb_state: 0.0,
            fb_damp: 0.0,
            comp_in_sq: 0.0,
            comp_out_sq: 0.0,
            rng: 0x2545_F491,
            bw_hz: 0.0,
            sr,
        };
        ch.set_sample_rate(sr);
        ch
    }

    /// Re-voice the anti-alias / reconstruction pair (cascaded = 24 dB/oct, like the
    /// 2x 2-pole Sallen-Key filters around a real MN3007/MN3207).
    fn set_bandwidth(&mut self, hz: f32) {
        let hz = hz.min(self.sr * 0.44);
        if (hz - self.bw_hz).abs() < 1.0 {
            return;
        }
        self.bw_hz = hz;
        self.aa_filter.set_params(BiquadKind::LowPass, hz, 0.62, 0.0, self.sr);
        self.recon_filter.set_params(BiquadKind::LowPass, hz, 0.85, 0.0, self.sr);
    }

    #[inline(always)]
    fn noise(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        ((x as i32) as f32) * (1.0 / 2147483648.0)
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        let max_samps = ((0.035 * sr) as usize).max(256);
        self.sr = sr;
        self.bbd_delay = DelayLine::new(max_samps);
        self.ref_delay = DelayLine::new(max_samps);
        let bw = if self.bw_hz > 0.0 { self.bw_hz } else { bbd_bandwidth_hz(0.55) };
        self.bw_hz = 0.0;
        self.set_bandwidth(bw);
        self.dc.set_sample_rate(sr);
        self.out_dc.set_sample_rate(sr);
        self.fb_state = 0.0;
        self.fb_damp = 0.0;
        self.comp_in_sq = 0.0;
        self.comp_out_sq = 0.0;
    }

    fn reset(&mut self) {
        self.bbd_delay.reset();
        self.ref_delay.reset();
        self.aa_filter.reset();
        self.recon_filter.reset();
        self.dc.reset();
        self.out_dc.reset();
        self.fb_state = 0.0;
        self.fb_damp = 0.0;
        self.comp_in_sq = 0.0;
        self.comp_out_sq = 0.0;
    }
}

pub struct BbdFlanger {
    sr: f32,
    rate_norm: f32,
    depth_norm: f32,
    manual_norm: f32,
    feedback_norm: f32, // 0.0 -> -0.92, 0.5 -> 0.0, 1.0 -> +0.92
    stereo_width_norm: f32,
    env_follow_norm: f32,
    tzf_norm: f32,
    mix_norm: f32,
    grit_norm: f32,
    bypass: bool,

    depth_sm: Smoother,
    manual_sm: Smoother,
    fb_sm: Smoother,
    mix_sm: Smoother,
    grit_sm: Smoother,

    lfo_phase: f32,
    synced_rate_hz: Option<f32>,
    env: f32,
    ch: [FlangerChannel; 2],
}

impl Default for BbdFlanger {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl BbdFlanger {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        Self {
            sr,
            rate_norm: 0.25,
            depth_norm: 0.65,
            manual_norm: 0.35,
            feedback_norm: 0.72,
            stereo_width_norm: 0.75,
            env_follow_norm: 0.0,
            tzf_norm: 0.0,
            mix_norm: 0.50,
            grit_norm: 0.55,
            bypass: false,
            depth_sm: Smoother::new(0.65, 12.0, sr),
            manual_sm: Smoother::new(0.35, 18.0, sr),
            fb_sm: Smoother::new(0.72 * 2.0 - 1.0, 12.0, sr),
            mix_sm: Smoother::new(0.50, 10.0, sr),
            grit_sm: Smoother::new(0.55, 25.0, sr),
            lfo_phase: 0.0,
            synced_rate_hz: None,
            env: 0.0,
            ch: [FlangerChannel::new(sr), FlangerChannel::new(sr)],
        }
    }

    /// Override the LFO rate in Hz (`0.05..=8.0 Hz`) for host-BPM tempo sync,
    /// or pass `None` to return to the free-running `rate` knob. Zero heap allocations.
    #[inline]
    pub fn set_synced_rate_hz(&mut self, hz: Option<f32>) {
        self.synced_rate_hz = match hz {
            Some(v) if v.is_finite() && v > 0.0 => Some(v.clamp(0.05, 8.0)),
            _ => None,
        };
    }

    /// Set tempo-synced LFO rate in Hz (`0.05..=8.0 Hz`).
    #[inline]
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.set_synced_rate_hz(Some(hz));
    }

    /// Active LFO rate in Hz (tempo-synced override or free-running `rate` knob).
    #[inline]
    pub fn active_rate_hz(&self) -> f32 {
        self.synced_rate_hz
            .unwrap_or_else(|| 0.05 * (160.0_f32).powf(self.rate_norm))
    }
}

impl VoltEffect for BbdFlanger {
    fn id(&self) -> &'static str {
        "bbd_flanger"
    }

    fn name(&self) -> &'static str {
        "Dual BBD / TZF Flanger"
    }

    fn family(&self) -> &'static str {
        "Modulation"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &FLANGER_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "rate" => self.rate_norm = v,
            "depth" => {
                self.depth_norm = v;
                self.depth_sm.set_target(v);
            }
            "manual" => {
                self.manual_norm = v;
                self.manual_sm.set_target(v);
            }
            "feedback" => {
                self.feedback_norm = v;
                self.fb_sm.set_target(v * 2.0 - 1.0);
            }
            "stereo_width" => self.stereo_width_norm = v,
            "env_follow" => self.env_follow_norm = v,
            "tzf" => self.tzf_norm = v,
            "mix" => {
                self.mix_norm = v;
                self.mix_sm.set_target(v);
            }
            "grit" => {
                self.grit_norm = v;
                self.grit_sm.set_target(v);
            }
            "bypass" => self.bypass = v >= 0.5,
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "grit" => Some(self.grit_norm),
            "rate" => Some(self.rate_norm),
            "depth" => Some(self.depth_norm),
            "manual" => Some(self.manual_norm),
            "feedback" => Some(self.feedback_norm),
            "stereo_width" => Some(self.stereo_width_norm),
            "env_follow" => Some(self.env_follow_norm),
            "tzf" => Some(self.tzf_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.depth_sm.set_time(12.0, self.sr);
        self.manual_sm.set_time(18.0, self.sr);
        self.fb_sm.set_time(12.0, self.sr);
        self.mix_sm.set_time(10.0, self.sr);
        self.grit_sm.set_time(25.0, self.sr);
        for c in &mut self.ch {
            c.set_sample_rate(self.sr);
        }
    }

    fn reset(&mut self) {
        self.depth_sm.snap(self.depth_norm);
        self.manual_sm.snap(self.manual_norm);
        self.fb_sm.snap(self.feedback_norm * 2.0 - 1.0);
        self.mix_sm.snap(self.mix_norm);
        self.grit_sm.snap(self.grit_norm);
        self.lfo_phase = 0.0;
        self.env = 0.0;
        for c in &mut self.ch {
            c.reset();
        }
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let sr = self.sr;
        // 0.05 .. 8.0 Hz exponential LFO rate (or host-BPM synced override)
        let rate_hz = self.active_rate_hz();
        let phase_inc = rate_hz / sr;
        let tzf_mode = self.tzf_norm >= 0.5;

        // Grit is re-voiced once per block (filters), smoothed per sample (drive / loop).
        let grit_blk = self.grit_sm.value().clamp(0.0, 1.0);
        let bw = bbd_bandwidth_hz(grit_blk);
        for c in &mut self.ch {
            c.set_bandwidth(bw);
        }
        // Gritty units sweep more in lock-step (narrower stereo image, more "in your face").
        let phase_offset = 0.5 * self.stereo_width_norm * (1.0 - 0.55 * grit_blk);

        let env_atk = 1.0 - (-1.0 / (0.005 * sr).max(1.0)).exp();
        let env_rel = 1.0 - (-1.0 / (0.120 * sr).max(1.0)).exp();

        // Fixed reference tape delay for Through-Zero Flanging (exact 2.2 ms midpoint)
        let ref_delay_samps = (0.0022 * sr).max(2.0);
        // Feedback-loop damping: shimmering 14 kHz (clean) down to a throaty 3.4 kHz (gritty)
        let damp_hz = (14000.0 * (0.243_f32).powf(grit_blk)).min(sr * 0.45);
        let damp_c = 1.0 - (-TAU * damp_hz / sr).exp();
        // NE570-style fast RMS compander smoothing (~6 ms time constant)
        let comp_c = 1.0 - (-1.0 / (0.006 * sr).max(1.0)).exp();
        const COMP_NOM: f32 = 0.30;
        const COMP_FLOOR: f32 = 0.015;
        // Roland SBF-325 / Bel BF-20 style stereo cross-feedback (spectral radius <= 1.0)
        let xfeed = (if tzf_mode { 0.10 } else { 0.12 }) * self.stereo_width_norm;

        for i in 0..n {
            let depth = self.depth_sm.next();
            let manual = self.manual_sm.next();
            let fb = (self.fb_sm.next() * 0.94).clamp(-0.94, 0.94);
            let mix = self.mix_sm.next();
            let grit = self.grit_sm.next();

            // Hotter input buffer + harder, asymmetric BBD / loop saturation as grit rises
            let in_drive = 1.0 + 0.9 * grit;
            let bbd_drive = 1.0 + 2.6 * grit;
            let bbd_bias = 0.22 * grit;
            let loop_drive = 1.0 + 2.2 * grit;
            let hiss_amt = 0.0018 * grit;

            // Strong equal-amplitude comb mix: 0.0 -> (1.0, 0.0), 0.5 -> (0.72, 0.72), 1.0 -> (0.0, 1.0)
            let angle = mix * core::f32::consts::FRAC_PI_2;
            let mid_boost = 1.0 + 0.0183 * (mix * PI).sin();
            let dry_g = angle.cos() * mid_boost;
            let wet_g = angle.sin() * mid_boost;

            let dry_l = left[i];
            let dry_r = right[i];

            // Stereo-linked envelope follower
            let peak = dry_l.abs().max(dry_r.abs());
            let ec = if peak > self.env { env_atk } else { env_rel };
            self.env = flush_denormal(self.env + (peak - self.env) * ec);
            let env_mod = (self.env * 2.5).min(1.0) * self.env_follow_norm;

            self.lfo_phase += phase_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }

            let lfo_l = analog_tri(self.lfo_phase);
            let lfo_r = analog_tri(self.lfo_phase + phase_offset);

            // Snapshot previous feedback states for symmetrical stereo cross-feedback
            let prev_fb_l = self.ch[0].fb_state;
            let prev_fb_r = self.ch[1].fb_state;

            for ch_idx in 0..2 {
                let c = &mut self.ch[ch_idx];
                let dry = if ch_idx == 0 { dry_l } else { dry_r };
                let lfo = if ch_idx == 0 { lfo_l } else { lfo_r };
                let fb_sig = if ch_idx == 0 {
                    prev_fb_l * (1.0 - xfeed) + prev_fb_r * xfeed
                } else {
                    prev_fb_r * (1.0 - xfeed) + prev_fb_l * xfeed
                };

                // Combine LFO and envelope modulation
                let mod_val = (lfo * (1.0 - 0.5 * self.env_follow_norm) + env_mod).clamp(0.0, 1.0);

                // Delay in samples
                let delay_samps = if tzf_mode {
                    // Symmetric exponential-around-zero sweep from 0.15 ms right through 2.2 ms to 4.25 ms
                    let u = ((mod_val - 0.5) * 2.0 + (manual - 0.5) * 0.4).clamp(-1.0, 1.0);
                    let exp_curve = ((12.0_f32).powf(u.abs()) - 1.0) / 11.0;
                    let sweep_span_ms = 0.35 + depth * 1.70;
                    let delay_ms = (2.2 + u.signum() * exp_curve * sweep_span_ms).clamp(0.15, 4.25);
                    (delay_ms * 0.001 * sr).max(1.0)
                } else {
                    // Exponential BBD comb sweep. Clean voicing lingers in the airy 0.12-1.5 ms
                    // "jet" zone; gritty voicing parks the notches lower (longer delays) for the
                    // throaty, metallic A/DA / Electric Mistress grind instead of a glassy whoosh.
                    let min_ms = 0.12 + manual * 1.45 + grit * 0.55;
                    let max_ms = min_ms + (0.45 + depth * 4.2) * (1.0 + 0.5 * grit);
                    let delay_ms = (min_ms * (max_ms / min_ms).powf(mod_val)).min(30.0);
                    (delay_ms * 0.001 * sr).max(1.0)
                };

                let wet = if tzf_mode {
                    // True phase-aligned TZF path: bypass heavy phase-shifting filters so wet matches dry_ref at 2.2 ms
                    let fb_in = fast_tanh((dry + fb_sig * fb) * (0.4 + 0.3 * grit)) * 2.5 / (1.0 + 0.75 * grit);
                    c.bbd_delay.push(fb_in);
                    let delayed_raw = c.bbd_delay.read_cubic(delay_samps);
                    let fb_dc = c.dc.tick(delayed_raw);
                    c.fb_damp = flush_denormal(c.fb_damp + (fb_dc - c.fb_damp) * damp_c);
                    c.fb_state = flush_denormal(fast_tanh(c.fb_damp));
                    delayed_raw
                } else {
                    // 512/1024-stage BBD path with NE570 2:1 / 1:2 RMS compander & stereo cross-feedback
                    let pre_bbd = dry * in_drive + fb_sig * fb;
                    let aa = c.aa_filter.tick(pre_bbd);
                    c.comp_in_sq =
                        flush_denormal(c.comp_in_sq + (aa * aa - c.comp_in_sq) * comp_c);
                    let env_in = c.comp_in_sq.sqrt().max(COMP_FLOOR);
                    let comp_g = (COMP_NOM / env_in).sqrt().clamp(0.45, 2.5);
                    // BBD charge-transfer saturation: clean = high headroom, gritty = asymmetric grind
                    let bbd_in = 2.0 * bbd_sat(aa * comp_g * 0.5, bbd_drive, bbd_bias);

                    c.bbd_delay.push(bbd_in);
                    let delayed_raw = c.bbd_delay.read_cubic(delay_samps);
                    // BBD bucket hiss rides in the compressed domain, so the expander makes it
                    // "breathe" with the playing exactly like a real companded flanger.
                    let hiss = c.noise() * hiss_amt;
                    let recon = c.dc.tick(c.recon_filter.tick(delayed_raw + hiss));

                    // Matching 1:2 RMS expander (exact unity-gain complement: comp_g * exp_g == 1.0)
                    c.comp_out_sq =
                        flush_denormal(c.comp_out_sq + (recon * recon - c.comp_out_sq) * comp_c);
                    let env_out = c.comp_out_sq.sqrt().max(COMP_FLOOR);
                    let exp_g = (env_out / COMP_NOM).clamp(0.40, 2.25);
                    let expanded = recon * exp_g;

                    c.fb_damp = flush_denormal(c.fb_damp + (expanded - c.fb_damp) * damp_c);
                    // Saturating regeneration loop: growls instead of ringing glassy when gritty
                    c.fb_state =
                        flush_denormal(1.8 * bbd_sat(c.fb_damp * (1.0 / 1.8), loop_drive, 0.6 * bbd_bias));
                    c.out_dc.tick(expanded / in_drive)
                };

                let out = if tzf_mode {
                    // Reference tape deck delay at exact 2.2 ms midpoint for dramatic phase-cancellation whoosh
                    c.ref_delay.push(dry);
                    let dry_ref = c.ref_delay.read_cubic(ref_delay_samps);
                    dry_ref * dry_g - wet * wet_g
                } else {
                    dry * dry_g + wet * wet_g
                };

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
// 2. ModRack — Multi-Mode Analog Modulation Unit
//    0 = JUN-6 BBD Stereo Chorus
//    1 = BI-TRON 24-Stage Analog Phaser
//    2 = Envelope Auto-Wah
//    3 = Optical Harmonic Tremolo
// ============================================================================

const MODRACK_CONTROLS: [ControlSpec; 8] = [
    ControlSpec::new("mode", "Mode", ControlGroup::Modulation, 0.0, false, ""),
    ControlSpec::new("rate", "Rate", ControlGroup::Modulation, 0.30, false, "Hz"),
    ControlSpec::new("depth", "Depth", ControlGroup::Modulation, 0.65, false, ""),
    ControlSpec::new("feedback", "Feedback", ControlGroup::Modulation, 0.35, false, ""),
    ControlSpec::new("tone", "Tone", ControlGroup::Modulation, 0.55, false, ""),
    ControlSpec::new("stereo", "Stereo", ControlGroup::Modulation, 0.75, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Modulation, 0.55, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[derive(Clone, Copy)]
struct FirstOrderAllpass {
    z1: f32,
}

impl FirstOrderAllpass {
    fn new() -> Self {
        Self { z1: 0.0 }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
    }

    #[inline(always)]
    fn tick(&mut self, x: f32, a: f32) -> f32 {
        let y = -a * x + self.z1;
        self.z1 = flush_denormal(x + a * y);
        y
    }
}

#[derive(Clone, Copy)]
struct SvfFilter {
    ic1eq: f32,
    ic2eq: f32,
}

impl SvfFilter {
    fn new() -> Self {
        Self {
            ic1eq: 0.0,
            ic2eq: 0.0,
        }
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Cytomic trapezoidal SVF returning (lowpass, bandpass).
    #[inline(always)]
    fn tick(&mut self, x: f32, freq: f32, q: f32, sr: f32) -> (f32, f32) {
        let f = freq.clamp(40.0, sr * 0.44);
        let g = (PI * f / sr).tan();
        let k = 1.0 / q.clamp(0.5, 14.0);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = flush_denormal(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal(2.0 * v2 - self.ic2eq);
        (v2, v1)
    }
}

#[derive(Clone)]
struct ModChannel {
    // Mode 0: JUN-6 BBD Chorus
    chorus_delay: DelayLine,
    chorus_lp: Biquad,
    chorus_fb: f32,
    // Mode 1: BI-TRON 24-Stage Analog Phaser
    phaser_stages: [FirstOrderAllpass; 24],
    phaser_fb: f32,
    // Mode 2: Envelope Auto-Wah
    wah_svf: SvfFilter,
    // Mode 3: Optical Harmonic Tremolo (4th-order Linkwitz-Riley crossover)
    trem_lp: [Biquad; 2],
    trem_hp: [Biquad; 2],
    trem_opt_lo: f32,
    trem_opt_hi: f32,
    // Shared output tone/DC
    dc: DcBlocker,
}

impl ModChannel {
    fn new(sr: f32) -> Self {
        let max_samps = ((0.030 * sr.max(8000.0)) as usize).max(256);
        let mut c = Self {
            chorus_delay: DelayLine::new(max_samps),
            chorus_lp: Biquad::bypass(),
            chorus_fb: 0.0,
            phaser_stages: [FirstOrderAllpass::new(); 24],
            phaser_fb: 0.0,
            wah_svf: SvfFilter::new(),
            trem_lp: [Biquad::bypass(); 2],
            trem_hp: [Biquad::bypass(); 2],
            trem_opt_lo: 0.5,
            trem_opt_hi: 0.5,
            dc: DcBlocker::new(sr),
        };
        c.set_sample_rate(sr, 0.55);
        c
    }

    fn set_sample_rate(&mut self, sr: f32, tone: f32) {
        let sr = sr.max(8000.0);
        let max_samps = ((0.030 * sr) as usize).max(256);
        self.chorus_delay = DelayLine::new(max_samps);
        self.dc.set_sample_rate(sr);
        self.update_tone(sr, tone);
    }

    fn update_tone(&mut self, sr: f32, tone: f32) {
        let sr = sr.max(8000.0);
        // BBD bandwidth: dark vintage (1.8 kHz) .. open modern (14 kHz), log taper
        let chorus_cut = 1800.0 * (14000.0_f32 / 1800.0).powf(tone);
        self.chorus_lp
            .set_params(BiquadKind::LowPass, chorus_cut, 0.707, 0.0, sr);
        // Harmonic tremolo crossover frequency (350 Hz .. 1400 Hz)
        // 4th-order Linkwitz-Riley (2x cascaded Butterworth Q = 1/sqrt(2)):
        // sums in-phase to exact 0 dB flat magnitude + allpass phase.
        let xover = 350.0 * (4.0_f32).powf(tone);
        let q_lr4 = core::f32::consts::FRAC_1_SQRT_2;
        for b in &mut self.trem_lp {
            b.set_params(BiquadKind::LowPass, xover, q_lr4, 0.0, sr);
        }
        for b in &mut self.trem_hp {
            b.set_params(BiquadKind::HighPass, xover, q_lr4, 0.0, sr);
        }
    }

    fn reset(&mut self) {
        self.chorus_delay.reset();
        self.chorus_lp.reset();
        self.chorus_fb = 0.0;
        for st in &mut self.phaser_stages {
            st.reset();
        }
        self.phaser_fb = 0.0;
        self.wah_svf.reset();
        for b in &mut self.trem_lp {
            b.reset();
        }
        for b in &mut self.trem_hp {
            b.reset();
        }
        self.trem_opt_lo = 0.5;
        self.trem_opt_hi = 0.5;
        self.dc.reset();
    }
}

pub struct ModRack {
    sr: f32,
    mode_norm: f32,
    mode: usize,
    rate_norm: f32,
    depth_norm: f32,
    feedback_norm: f32,
    tone_norm: f32,
    stereo_norm: f32,
    mix_norm: f32,
    bypass: bool,

    depth_sm: Smoother,
    fb_sm: Smoother,
    mix_sm: Smoother,

    lfo_phase: f32,
    synced_rate_hz: Option<f32>,
    wah_env: f32,
    ch: [ModChannel; 2],
}

impl Default for ModRack {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl ModRack {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        Self {
            sr,
            mode_norm: 0.0,
            mode: 0,
            rate_norm: 0.30,
            depth_norm: 0.65,
            feedback_norm: 0.35,
            tone_norm: 0.55,
            stereo_norm: 0.75,
            mix_norm: 0.55,
            bypass: false,
            depth_sm: Smoother::new(0.65, 12.0, sr),
            fb_sm: Smoother::new(0.35, 12.0, sr),
            mix_sm: Smoother::new(0.55, 10.0, sr),
            lfo_phase: 0.0,
            synced_rate_hz: None,
            wah_env: 0.0,
            ch: [ModChannel::new(sr), ModChannel::new(sr)],
        }
    }

    /// Override the LFO rate in Hz (`0.08..=10.0 Hz`) for host-BPM tempo sync,
    /// or pass `None` to return to the free-running `rate` knob. Zero heap allocations.
    #[inline]
    pub fn set_synced_rate_hz(&mut self, hz: Option<f32>) {
        self.synced_rate_hz = match hz {
            Some(v) if v.is_finite() && v > 0.0 => Some(v.clamp(0.08, 10.0)),
            _ => None,
        };
    }

    /// Set tempo-synced LFO rate in Hz (`0.08..=10.0 Hz`).
    #[inline]
    pub fn set_rate_hz(&mut self, hz: f32) {
        self.set_synced_rate_hz(Some(hz));
    }

    /// Active LFO rate in Hz (tempo-synced override or free-running `rate` knob).
    #[inline]
    pub fn active_rate_hz(&self) -> f32 {
        self.synced_rate_hz
            .unwrap_or_else(|| 0.08 * (125.0_f32).powf(self.rate_norm))
    }
}

impl VoltEffect for ModRack {
    fn id(&self) -> &'static str {
        "mod_rack"
    }

    fn name(&self) -> &'static str {
        "Analog Modulation Rack"
    }

    fn family(&self) -> &'static str {
        "Modulation"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &MODRACK_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "mode" => {
                self.mode_norm = v;
                self.mode = (v * 3.0).round() as usize;
            }
            "rate" => self.rate_norm = v,
            "depth" => {
                self.depth_norm = v;
                self.depth_sm.set_target(v);
            }
            "feedback" => {
                self.feedback_norm = v;
                self.fb_sm.set_target(v);
            }
            "tone" => {
                self.tone_norm = v;
                let sr = self.sr;
                for c in &mut self.ch {
                    c.update_tone(sr, v);
                }
            }
            "stereo" => self.stereo_norm = v,
            "mix" => {
                self.mix_norm = v;
                self.mix_sm.set_target(v);
            }
            "bypass" => self.bypass = v >= 0.5,
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f32> {
        match id {
            "mode" => Some(self.mode_norm),
            "rate" => Some(self.rate_norm),
            "depth" => Some(self.depth_norm),
            "feedback" => Some(self.feedback_norm),
            "tone" => Some(self.tone_norm),
            "stereo" => Some(self.stereo_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.depth_sm.set_time(12.0, self.sr);
        self.fb_sm.set_time(12.0, self.sr);
        self.mix_sm.set_time(10.0, self.sr);
        let tone = self.tone_norm;
        for c in &mut self.ch {
            c.set_sample_rate(self.sr, tone);
        }
    }

    fn reset(&mut self) {
        self.depth_sm.snap(self.depth_norm);
        self.fb_sm.snap(self.feedback_norm);
        self.mix_sm.snap(self.mix_norm);
        self.lfo_phase = 0.0;
        self.wah_env = 0.0;
        for c in &mut self.ch {
            c.reset();
        }
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.bypass {
            return;
        }
        let n = left.len().min(right.len());
        let sr = self.sr;

        // Exponential LFO rate: 0.08 .. 10.0 Hz (or host-BPM synced override)
        let rate_hz = self.active_rate_hz();
        let phase_inc = rate_hz / sr;
        let phase_offset = 0.5 * self.stereo_norm;

        // Envelope follower coeffs for Auto-Wah
        let wah_atk = 1.0 - (-1.0 / (0.004 * sr).max(1.0)).exp();
        let wah_rel_ms = 35.0 + (1.0 - self.rate_norm) * 265.0;
        let wah_rel = 1.0 - (-1.0 / (wah_rel_ms * 0.001 * sr).max(1.0)).exp();

        // Optical vactrol rise/fall coeffs for Harmonic Tremolo
        let opt_rise = 1.0 - (-1.0 / (0.006 * sr).max(1.0)).exp();
        let opt_fall = 1.0 - (-1.0 / (0.028 * sr).max(1.0)).exp();

        for i in 0..n {
            let depth = self.depth_sm.next();
            let fb = self.fb_sm.next();
            let mix = self.mix_sm.next();

            self.lfo_phase += phase_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }

            let dry_l = left[i];
            let dry_r = right[i];

            match self.mode {
                // 0: JUN-6 BBD Stereo Chorus
                0 => {
                    let lfo_l = analog_tri(self.lfo_phase);
                    let lfo_r = analog_tri(self.lfo_phase + phase_offset);
                    // Feedback walks from lush chorus into metallic, flanger-ish regen
                    let fb_amt = fb * 0.68;

                    for ch_idx in 0..2 {
                        let c = &mut self.ch[ch_idx];
                        let dry = if ch_idx == 0 { dry_l } else { dry_r };
                        let lfo = if ch_idx == 0 { lfo_l } else { lfo_r };

                        // Classic Juno dual-BBD sweep ~2.2 ms .. 8.5 ms
                        let delay_ms = 2.2 + (0.6 + 5.7 * depth) * lfo;
                        let delay_samps = (delay_ms * 0.001 * sr).max(1.5);

                        let bbd_in = fast_tanh(dry + c.chorus_fb * fb_amt);
                        c.chorus_delay.push(bbd_in);
                        let tapped = c.chorus_delay.read_cubic(delay_samps);
                        let wet = c.dc.tick(c.chorus_lp.tick(tapped));
                        c.chorus_fb = flush_denormal(wet);

                        let out = dry * (1.0 - mix * 0.5) + wet * mix;
                        if ch_idx == 0 {
                            left[i] = out;
                        } else {
                            right[i] = out;
                        }
                    }
                }

                // 1: BI-TRON 24-Stage Analog Phaser
                1 => {
                    let lfo_l = analog_tri(self.lfo_phase);
                    let lfo_r = analog_tri(self.lfo_phase + phase_offset);
                    // Resonance taper even in dB (peak ~ -20log(1-g)) instead of only waking up
                    // in the last third of the knob
                    let fb_amt = 0.82 * (1.0 - (10.0_f32).powf(-1.4 * fb)) / (1.0 - (10.0_f32).powf(-1.4));
                    let base_hz = 120.0 + self.tone_norm * 320.0;

                    for ch_idx in 0..2 {
                        let c = &mut self.ch[ch_idx];
                        let dry = if ch_idx == 0 { dry_l } else { dry_r };
                        let lfo = if ch_idx == 0 { lfo_l } else { lfo_r };

                        let sweep_hz =
                            (base_hz * (18.0_f32).powf(lfo * depth)).clamp(80.0, sr * 0.38);
                        let tan_w = (PI * sweep_hz / sr).tan();
                        let ap_a = ((1.0 - tan_w) / (1.0 + tan_w)).clamp(-0.995, 0.995);

                        let mut s = fast_tanh(dry + c.phaser_fb * fb_amt);
                        for st in &mut c.phaser_stages {
                            s = st.tick(s, ap_a);
                        }
                        let wet = c.dc.tick(s);
                        c.phaser_fb = flush_denormal(fast_tanh(wet));

                        let out = dry * (1.0 - mix * 0.5) + wet * mix * 0.75;
                        if ch_idx == 0 {
                            left[i] = out;
                        } else {
                            right[i] = out;
                        }
                    }
                }

                // 2: Envelope Auto-Wah
                2 => {
                    let peak = dry_l.abs().max(dry_r.abs());
                    let ec = if peak > self.wah_env {
                        wah_atk
                    } else {
                        wah_rel
                    };
                    self.wah_env = flush_denormal(self.wah_env + (peak - self.wah_env) * ec);

                    let env_scaled = (self.wah_env * 3.2).min(1.0);
                    let q = 1.2 + fb * 9.5;
                    let bp_blend = self.tone_norm; // 0=LPF, 1=BPF

                    for ch_idx in 0..2 {
                        let c = &mut self.ch[ch_idx];
                        let dry = if ch_idx == 0 { dry_l } else { dry_r };
                        // Subtle stereo frequency spread for wide stereo auto-wah
                        let spread = if ch_idx == 0 {
                            1.0 - 0.14 * self.stereo_norm
                        } else {
                            1.0 + 0.14 * self.stereo_norm
                        };
                        let cutoff =
                            (180.0 * (16.0_f32).powf(env_scaled * depth) * spread).clamp(90.0, 5200.0);
                        let (lp, bp) = c.wah_svf.tick(dry, cutoff, q, sr);
                        let wet = fast_tanh((lp * (1.0 - bp_blend) + bp * bp_blend * 1.45) * 1.1);

                        let out = dry * (1.0 - mix) + wet * mix;
                        if ch_idx == 0 {
                            left[i] = out;
                        } else {
                            right[i] = out;
                        }
                    }
                }

                // 3: Optical Harmonic Tremolo
                _ => {
                    let ph_l = self.lfo_phase * TAU;
                    let ph_r = (self.lfo_phase + phase_offset * 0.5) * TAU;

                    for ch_idx in 0..2 {
                        let c = &mut self.ch[ch_idx];
                        let dry = if ch_idx == 0 { dry_l } else { dry_r };
                        let ph = if ch_idx == 0 { ph_l } else { ph_r };

                        // Target lamp drive for low and high bands in anti-phase.
                        // Feedback = LFO shape: smooth sine (0) .. choppy square-ish pulse (1)
                        let shp = 1.0 + 7.0 * fb;
                        let s = fast_tanh(ph.sin() * shp) / fast_tanh(shp);
                        let lamp_lo = 0.5 + 0.5 * s;
                        let lamp_hi = 0.5 - 0.5 * s;

                        // Vactrol asymmetric rise/fall smoothing
                        let c_lo = if lamp_lo > c.trem_opt_lo {
                            opt_rise
                        } else {
                            opt_fall
                        };
                        let c_hi = if lamp_hi > c.trem_opt_hi {
                            opt_rise
                        } else {
                            opt_fall
                        };
                        c.trem_opt_lo =
                            flush_denormal(c.trem_opt_lo + (lamp_lo - c.trem_opt_lo) * c_lo);
                        c.trem_opt_hi =
                            flush_denormal(c.trem_opt_hi + (lamp_hi - c.trem_opt_hi) * c_hi);

                        let lo1 = c.trem_lp[0].tick(dry);
                        let lo_band = c.trem_lp[1].tick(lo1);
                        let hi1 = c.trem_hp[0].tick(dry);
                        let hi_band = c.trem_hp[1].tick(hi1);

                        let gain_lo = 1.0 - depth * (1.0 - c.trem_opt_lo);
                        let gain_hi = 1.0 - depth * (1.0 - c.trem_opt_hi);
                        let wet = lo_band * gain_lo + hi_band * gain_hi;

                        let out = dry * (1.0 - mix) + wet * mix;
                        if ch_idx == 0 {
                            left[i] = out;
                        } else {
                            right[i] = out;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_signal(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0; n];
        let mut r = vec![0.0; n];
        for i in 0..n {
            let t = i as f32 / 48000.0;
            l[i] = 0.35 * (TAU * 261.63 * t).sin();
            r[i] = 0.35 * (TAU * 329.63 * t).sin();
        }
        (l, r)
    }

    #[test]
    fn bbd_flanger_modes_bipolar_feedback_and_bypass() {
        let mut flg = BbdFlanger::new(48000.0);
        let (orig_l, orig_r) = test_signal(1024);

        flg.set_control("bypass", 1.0);
        assert!(flg.bypassed());
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        flg.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        flg.set_control("bypass", 0.0);
        // Test both BBD and TZF modes with extreme negative and positive feedback
        for tzf in [0.0, 1.0] {
            for fb in [0.0, 0.5, 1.0] {
                flg.reset();
                flg.set_control("tzf", tzf);
                flg.set_control("feedback", fb);
                flg.set_control("env_follow", 0.4);
                let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
                flg.process(&mut l, &mut r);
                assert!(l.iter().all(|x| x.is_finite() && x.abs() < 8.0));
                assert!(r.iter().all(|x| x.is_finite() && x.abs() < 8.0));
            }
        }
    }

    #[test]
    fn bbd_flanger_compander_and_stereo_crossfeed() {
        let mut flg = BbdFlanger::new(48000.0);
        flg.set_control("tzf", 0.0);
        flg.set_control("feedback", 0.85);
        flg.set_control("stereo_width", 1.0);
        flg.set_control("mix", 0.5);

        let n = 2048;
        let mut l: Vec<f32> = (0..n)
            .map(|i| 0.4 * (TAU * 440.0 * i as f32 / 48000.0).sin())
            .collect();
        let mut r = vec![0.0_f32; n];
        flg.process(&mut l, &mut r);

        assert!(l.iter().all(|x| x.is_finite() && x.abs() < 6.0));
        assert!(r.iter().all(|x| x.is_finite() && x.abs() < 6.0));
        // Stereo cross-feedback should bleed lush comb energy into the silent right channel
        let r_energy: f32 = r[512..].iter().map(|x| x * x).sum();
        assert!(
            r_energy > 1e-4,
            "expected stereo cross-feedback energy in R channel, got {r_energy}"
        );
    }

    #[test]
    fn mod_rack_all_modes_finite_and_bypass() {
        let mut rack = ModRack::new(48000.0);
        let (orig_l, orig_r) = test_signal(1024);

        rack.set_bypassed(true);
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        rack.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        rack.set_bypassed(false);
        rack.set_control("feedback", 0.9);
        for m in [0.0, 0.34, 0.67, 1.0] {
            rack.reset();
            rack.set_control("mode", m);
            let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
            rack.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 8.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 8.0));
        }
    }

    #[test]
    fn mod_rack_harmonic_tremolo_flat_crossover() {
        let sr = 48000.0_f32;
        let mut rack = ModRack::new(sr);
        rack.set_control("mode", 1.0); // Mode 3: Optical Harmonic Tremolo
        rack.set_control("depth", 0.0); // gain_lo == gain_hi == 1.0
        rack.set_control("mix", 1.0); // 100% wet

        for &tone in &[0.0_f32, 0.5, 1.0] {
            rack.set_control("tone", tone);
            rack.reset();
            let xover = 350.0 * (4.0_f32).powf(tone);

            let n = 8192usize;
            let amp = 0.5_f32;
            let mut l: Vec<f32> = (0..n)
                .map(|i| amp * (TAU * xover * i as f32 / sr).sin())
                .collect();
            let mut r = l.clone();
            rack.process(&mut l, &mut r);

            let in_rms = amp * core::f32::consts::FRAC_1_SQRT_2;
            let out_rms = (l[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
            let gain_db = 20.0 * (out_rms / in_rms).log10();
            assert!(
                gain_db.abs() < 0.25,
                "tone={tone} (xover={xover:.1} Hz): expected flat magnitude (±0.25 dB), got {gain_db:.3} dB"
            );
        }
    }
}
