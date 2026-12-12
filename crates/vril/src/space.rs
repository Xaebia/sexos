//! Circuit-modeled 3-Head RE-201 Tape Echo and 8-Line Hadamard FDN Studio Reverb.
//! Zero external dependencies; zero heap allocations inside `process()`.

use core::f32::consts::TAU;

use crate::dsp::{
    fast_tanh, flush_denormal, Biquad, BiquadKind, DcBlocker, DelayLine, Smoother,
};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

// ============================================================================
// 1. TapeEcho — 3-Head RE-201 Style Magnetic Tape Echo
// ============================================================================

const TAPE_CONTROLS: [ControlSpec; 9] = [
    ControlSpec::new("heads", "Tape Heads", ControlGroup::Time, 0.50, false, ""),
    ControlSpec::new("time", "Time", ControlGroup::Time, 0.35, false, "ms"),
    ControlSpec::new("feedback", "Feedback", ControlGroup::Time, 0.45, false, ""),
    ControlSpec::new("wow_flutter", "Wow/Flutter", ControlGroup::Time, 0.30, false, ""),
    ControlSpec::new("tape_sat", "Tape Sat", ControlGroup::Time, 0.40, false, ""),
    ControlSpec::new("tone", "Tone", ControlGroup::Eq, 0.55, false, ""),
    ControlSpec::new("ping_pong", "Ping-Pong", ControlGroup::Time, 0.35, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Time, 0.35, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Classic RE-201 multi-head playback tap masks (Head 1, Head 2, Head 3).
const HEAD_MODES: [[f32; 3]; 7] = [
    [1.0, 0.0, 0.0],   // 0: Head 1 only
    [0.0, 1.0, 0.0],   // 1: Head 2 only
    [0.0, 0.0, 1.0],   // 2: Head 3 only
    [0.72, 0.72, 0.0], // 3: Heads 1 + 2
    [0.0, 0.72, 0.72], // 4: Heads 2 + 3
    [0.72, 0.0, 0.72], // 5: Heads 1 + 3
    [0.58, 0.58, 0.58], // 6: All 3 Heads (1 + 2 + 3)
];

/// Physical tape head spacing ratios relative to Head 3 (longest delay).
const HEAD_RATIOS: [f32; 3] = [0.46, 0.73, 1.0];

#[derive(Clone)]
struct TapeChannel {
    delay: DelayLine,
    tone_lp: Biquad,
    head_hp: Biquad,
    dc: DcBlocker,
    fb_sample: f32,
}

impl TapeChannel {
    fn new(sr: f32) -> Self {
        let max_samps = ((1.40 * sr.max(8000.0)) as usize).max(4096);
        let mut ch = Self {
            delay: DelayLine::new(max_samps),
            tone_lp: Biquad::bypass(),
            head_hp: Biquad::bypass(),
            dc: DcBlocker::new(sr),
            fb_sample: 0.0,
        };
        ch.update_filters(sr, 0.55);
        ch
    }

    fn set_sample_rate(&mut self, sr: f32, tone: f32) {
        let sr = sr.max(8000.0);
        let max_samps = ((1.40 * sr) as usize).max(4096);
        self.delay = DelayLine::new(max_samps);
        self.dc.set_sample_rate(sr);
        self.fb_sample = 0.0;
        self.update_filters(sr, tone);
    }

    fn update_filters(&mut self, sr: f32, tone: f32) {
        let sr = sr.max(8000.0);
        let lp_hz = 1100.0 * (9.5_f32).powf(tone); // ~1.1 kHz .. 10.5 kHz
        self.tone_lp
            .set_params(BiquadKind::LowPass, lp_hz, 0.70, 0.0, sr);
        // Classic magnetic tape head bump + sub rolloff
        self.head_hp
            .set_params(BiquadKind::HighPass, 75.0, 0.85, 0.0, sr);
    }

    fn reset(&mut self) {
        self.delay.reset();
        self.tone_lp.reset();
        self.head_hp.reset();
        self.dc.reset();
        self.fb_sample = 0.0;
    }
}

pub struct TapeEcho {
    sr: f32,
    heads_norm: f32,
    head_mode: usize,
    time_norm: f32,
    feedback_norm: f32,
    wow_flutter_norm: f32,
    tape_sat_norm: f32,
    tone_norm: f32,
    ping_pong_norm: f32,
    mix_norm: f32,
    bypass: bool,

    time_ms_sm: Smoother,
    synced_time_ms: Option<f32>,
    fb_sm: Smoother,
    mix_sm: Smoother,

    wow_phase: f32,
    flutter_phase: f32,
    ch: [TapeChannel; 2],
}

impl Default for TapeEcho {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl TapeEcho {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let init_time_ms = Self::norm_to_ms(0.35);
        Self {
            sr,
            heads_norm: 0.50,
            head_mode: 3,
            time_norm: 0.35,
            feedback_norm: 0.45,
            wow_flutter_norm: 0.30,
            tape_sat_norm: 0.40,
            tone_norm: 0.55,
            ping_pong_norm: 0.35,
            mix_norm: 0.35,
            bypass: false,
            time_ms_sm: Smoother::new(init_time_ms, 55.0, sr),
            synced_time_ms: None,
            fb_sm: Smoother::new(0.45, 15.0, sr),
            mix_sm: Smoother::new(0.35, 10.0, sr),
            wow_phase: 0.0,
            flutter_phase: 0.0,
            ch: [TapeChannel::new(sr), TapeChannel::new(sr)],
        }
    }

    #[inline]
    fn norm_to_ms(norm: f32) -> f32 {
        // Exponential mapping: 20 ms .. 1200 ms
        20.0 * (60.0_f32).powf(norm.clamp(0.0, 1.0))
    }

    /// Override delay time directly in milliseconds (`20.0..=1200.0 ms`) for host-BPM tempo sync,
    /// or pass `None` to return to the free-running `time` knob. Zero heap allocations.
    #[inline]
    pub fn set_synced_time_ms(&mut self, ms: Option<f32>) {
        match ms {
            Some(v) if v.is_finite() && v > 0.0 => {
                let clamped = v.clamp(20.0, 1200.0);
                self.synced_time_ms = Some(clamped);
                self.time_ms_sm.set_target(clamped);
            }
            _ => {
                self.synced_time_ms = None;
                self.time_ms_sm.set_target(Self::norm_to_ms(self.time_norm));
            }
        }
    }

    /// Set synced delay time in milliseconds (`20.0..=1200.0 ms`). Zero heap allocations.
    #[inline]
    pub fn set_time_ms(&mut self, ms: f32) {
        self.set_synced_time_ms(Some(ms));
    }

    /// Active target delay time in milliseconds (tempo-synced override or free-running knob).
    #[inline]
    pub fn target_time_ms(&self) -> f32 {
        self.synced_time_ms
            .unwrap_or_else(|| Self::norm_to_ms(self.time_norm))
    }

    /// Estimated delay tail length in samples until -60 dB decay (0 when bypassed or dry).
    pub fn tail_samples(&self) -> usize {
        if self.bypass || self.mix_norm <= 1e-4 {
            return 0;
        }
        let base_sec = self.target_time_ms() * 0.001;
        let fb = (self.feedback_norm * 0.92).min(0.98);
        let repeats = if fb < 0.01 {
            1.0
        } else {
            (-3.0 / fb.log10()).clamp(1.0, 20.0)
        };
        (base_sec * repeats * self.sr).round().max(0.0) as usize
    }
}

impl VoltEffect for TapeEcho {
    fn id(&self) -> &'static str {
        "tape_echo"
    }

    fn name(&self) -> &'static str {
        "RE-201 3-Head Tape Echo"
    }

    fn family(&self) -> &'static str {
        "Time"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &TAPE_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "heads" => {
                self.heads_norm = v;
                self.head_mode = (v * 6.0).round() as usize;
            }
            "time" => {
                self.time_norm = v;
                if self.synced_time_ms.is_none() {
                    self.time_ms_sm.set_target(Self::norm_to_ms(v));
                }
            }
            "feedback" => {
                self.feedback_norm = v;
                self.fb_sm.set_target(v);
            }
            "wow_flutter" => self.wow_flutter_norm = v,
            "tape_sat" => self.tape_sat_norm = v,
            "tone" => {
                self.tone_norm = v;
                let sr = self.sr;
                for c in &mut self.ch {
                    c.update_filters(sr, v);
                }
            }
            "ping_pong" => self.ping_pong_norm = v,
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
            "heads" => Some(self.heads_norm),
            "time" => Some(self.time_norm),
            "feedback" => Some(self.feedback_norm),
            "wow_flutter" => Some(self.wow_flutter_norm),
            "tape_sat" => Some(self.tape_sat_norm),
            "tone" => Some(self.tone_norm),
            "ping_pong" => Some(self.ping_pong_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.time_ms_sm.set_time(55.0, self.sr);
        self.fb_sm.set_time(15.0, self.sr);
        self.mix_sm.set_time(10.0, self.sr);
        let tone = self.tone_norm;
        for c in &mut self.ch {
            c.set_sample_rate(self.sr, tone);
        }
    }

    fn reset(&mut self) {
        self.time_ms_sm.snap(self.target_time_ms());
        self.fb_sm.snap(self.feedback_norm);
        self.mix_sm.snap(self.mix_norm);
        self.wow_phase = 0.0;
        self.flutter_phase = 0.0;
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
        let head_gains = HEAD_MODES[self.head_mode.min(HEAD_MODES.len() - 1)];
        let head_norm = 1.0 / (head_gains[0] + head_gains[1] + head_gains[2]).max(1.0);

        // Capstan wow (~0.65 Hz) + pinch-roller flutter (~5.8 Hz)
        let wow_inc = TAU * 0.65 / sr;
        let flut_inc = TAU * 5.80 / sr;
        let wf_amt = self.wow_flutter_norm;
        // Record-head saturation with unity small-signal gain: Sat adds harmonic grit and
        // compresses peaks, it must not add loop gain (that made the default patch run away).
        let sat_drive = 1.0 + 9.0 * self.tape_sat_norm * self.tape_sat_norm.sqrt();
        let sat_inv = 1.0 / sat_drive;
        let pp = self.ping_pong_norm;

        for i in 0..n {
            let base_ms = self.time_ms_sm.next();
            // Intensity: even growth of repeats, warm self-oscillation only in the last ~15%
            // (loop losses from the tone/head filters bring the effective gain under 1 below that)
            let fb = self.fb_sm.next() * 1.18;
            let mix = self.mix_sm.next();

            self.wow_phase += wow_inc;
            if self.wow_phase >= TAU {
                self.wow_phase -= TAU;
            }
            self.flutter_phase += flut_inc;
            if self.flutter_phase >= TAU {
                self.flutter_phase -= TAU;
            }

            // Slightly decorrelated wow/flutter between stereo tape tracks
            let mod_l_ms = wf_amt
                * (2.8 * self.wow_phase.sin() + 0.55 * self.flutter_phase.sin());
            let mod_r_ms = wf_amt
                * (2.8 * (self.wow_phase + 1.1).sin() + 0.55 * (self.flutter_phase + 2.1).sin());

            let base_samps = base_ms * 0.001 * sr;
            let mod_l = mod_l_ms * 0.001 * sr;
            let mod_r = mod_r_ms * 0.001 * sr;

            // Read 3 playback heads for L and R
            let mut wet_l = 0.0_f32;
            let mut wet_r = 0.0_f32;
            for h in 0..3 {
                let g = head_gains[h];
                if g > 0.0 {
                    let dl = (base_samps * HEAD_RATIOS[h] + mod_l).max(2.0);
                    let dr = (base_samps * HEAD_RATIOS[h] + mod_r).max(2.0);
                    wet_l += self.ch[0].delay.read_cubic(dl) * g;
                    wet_r += self.ch[1].delay.read_cubic(dr) * g;
                }
            }

            // Tape EQ + DC blocking in playback/feedback path
            let eq_l = self.ch[0].dc.tick(self.ch[0].head_hp.tick(self.ch[0].tone_lp.tick(wet_l)));
            let eq_r = self.ch[1].dc.tick(self.ch[1].head_hp.tick(self.ch[1].tone_lp.tick(wet_r)));

            // Cross-feed (ping-pong) feedback matrix (normalized by active head sum)
            let fb_l = (eq_l * (1.0 - pp) + eq_r * pp) * head_norm;
            let fb_r = (eq_r * (1.0 - pp) + eq_l * pp) * head_norm;

            let dry_l = left[i];
            let dry_r = right[i];

            // Record head magnetic tape saturation (subtle asymmetric oxide bias, exact zero-DC offset)
            let bias = 0.005 * self.tape_sat_norm;
            let bias_dc = fast_tanh(bias * sat_drive) * sat_inv;
            let rec_l = fast_tanh((dry_l + fb_l * fb + bias) * sat_drive) * sat_inv - bias_dc;
            let rec_r = fast_tanh((dry_r + fb_r * fb + bias) * sat_drive) * sat_inv - bias_dc;

            self.ch[0].delay.push(flush_denormal(rec_l));
            self.ch[1].delay.push(flush_denormal(rec_r));
            self.ch[0].fb_sample = flush_denormal(eq_l);
            self.ch[1].fb_sample = flush_denormal(eq_r);

            left[i] = dry_l * (1.0 - mix) + eq_l * mix;
            right[i] = dry_r * (1.0 - mix) + eq_r * mix;
        }
    }
}

// ============================================================================
// 2. StudioReverb — 8-Line Hadamard FDN Reverb
//    0 = Concert Hall
//    1 = Vintage Plate-140
//    2 = Spring-636
//    3 = Gated 80s Verb
// ============================================================================

const REVERB_CONTROLS: [ControlSpec; 8] = [
    ControlSpec::new("mode", "Algorithm", ControlGroup::Space, 0.0, false, ""),
    ControlSpec::new("decay", "Decay", ControlGroup::Space, 0.50, false, "s"),
    ControlSpec::new("predelay", "Pre-Delay", ControlGroup::Space, 0.15, false, "ms"),
    ControlSpec::new("damping", "Damping", ControlGroup::Space, 0.45, false, ""),
    ControlSpec::new("size", "Size", ControlGroup::Space, 0.55, false, ""),
    ControlSpec::new("mod_depth", "Mod Depth", ControlGroup::Space, 0.35, false, ""),
    ControlSpec::new("mix", "Mix", ControlGroup::Space, 0.30, false, ""),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

/// Mutually prime base FDN delay times (in ms) for the 4 reverb algorithms.
const FDN_TIMES_MS: [[f32; 8]; 4] = [
    // 0: Concert Hall — spacious prime lengths
    [29.7, 37.1, 41.9, 47.3, 53.7, 59.3, 67.1, 73.9],
    // 1: Vintage Plate-140 — fast dense metallic reflections
    [13.3, 17.9, 21.1, 24.7, 29.3, 33.1, 37.9, 41.7],
    // 2: Spring-636 — short resonant tank modes
    [11.7, 14.3, 17.1, 20.9, 24.1, 28.7, 32.3, 36.9],
    // 3: Gated 80s Verb — dense room/plate core fed into non-linear gate
    [16.3, 19.7, 23.9, 27.1, 31.7, 35.9, 40.1, 45.3],
];

/// Input diffuser prime delay times (in ms) for L and R.
const DIFF_TIMES_MS: [[f32; 4]; 2] = [
    [4.7, 7.3, 11.1, 15.7],
    [5.3, 8.1, 11.9, 16.3],
];

/// Dragonfly / Freeverb3-style 6-tap prime-spaced stereo Early Reflections (in ms)
/// per algorithm: `[mode][channel][tap]`.
const ER_TIMES_MS: [[[f32; 6]; 2]; 4] = [
    // 0: Concert Hall — spacious 3D room boundaries
    [
        [4.3, 11.7, 19.1, 29.3, 41.9, 53.7],
        [5.9, 13.1, 22.7, 31.3, 43.3, 57.1],
    ],
    // 1: Vintage Plate-140 — fast, dense steel-plate onset
    [
        [1.9, 4.7, 8.3, 13.7, 19.9, 27.1],
        [2.3, 5.3, 9.7, 14.9, 21.1, 28.3],
    ],
    // 2: Spring-636 — short clustered spring-tank bounces
    [
        [2.9, 6.1, 10.3, 15.1, 20.3, 25.7],
        [3.1, 6.7, 10.9, 15.7, 21.7, 26.9],
    ],
    // 3: Gated 80s Verb — punchy non-linear studio room cluster
    [
        [3.7, 8.9, 14.3, 21.1, 29.9, 38.3],
        [4.1, 9.7, 15.7, 22.9, 31.1, 40.1],
    ],
];

/// Alternating-polarity geometric tap gains for decorrelated 3D early reflections.
const ER_GAINS: [f32; 6] = [0.42, -0.34, 0.28, -0.22, 0.18, -0.14];

/// Mode-specific early reflection air-absorption brightness (Hz).
const ER_BRIGHTNESS_HZ: [f32; 4] = [6500.0, 11500.0, 3800.0, 9000.0];

/// Mode-specific direct ER blend weight into wet stereo output.
const ER_WET_MIX: [f32; 4] = [0.42, 0.34, 0.28, 0.50];

/// Normalized 8-point Walsh-Hadamard transform (orthogonal, energy-preserving).
#[inline(always)]
fn hadamard8(x: &mut [f32; 8]) {
    // Stage 1
    let a0 = x[0] + x[1];
    let a1 = x[0] - x[1];
    let a2 = x[2] + x[3];
    let a3 = x[2] - x[3];
    let a4 = x[4] + x[5];
    let a5 = x[4] - x[5];
    let a6 = x[6] + x[7];
    let a7 = x[6] - x[7];
    // Stage 2
    let b0 = a0 + a2;
    let b1 = a1 + a3;
    let b2 = a0 - a2;
    let b3 = a1 - a3;
    let b4 = a4 + a6;
    let b5 = a5 + a7;
    let b6 = a4 - a6;
    let b7 = a5 - a7;
    // Stage 3 + 1/sqrt(8) normalization
    const INV_SQRT8: f32 = 0.35355338;
    x[0] = (b0 + b4) * INV_SQRT8;
    x[1] = (b1 + b5) * INV_SQRT8;
    x[2] = (b2 + b6) * INV_SQRT8;
    x[3] = (b3 + b7) * INV_SQRT8;
    x[4] = (b0 - b4) * INV_SQRT8;
    x[5] = (b1 - b5) * INV_SQRT8;
    x[6] = (b2 - b6) * INV_SQRT8;
    x[7] = (b3 - b7) * INV_SQRT8;
}

#[derive(Clone)]
struct AllpassDiffuser {
    delay: DelayLine,
    delay_samps: f32,
}

impl AllpassDiffuser {
    fn new(ms: f32, sr: f32) -> Self {
        let samps = (ms * 0.001 * sr.max(8000.0)).max(4.0);
        Self {
            delay: DelayLine::new((samps as usize) + 16),
            delay_samps: samps,
        }
    }

    fn reset(&mut self) {
        self.delay.reset();
    }

    #[inline(always)]
    fn tick(&mut self, x: f32, g: f32) -> f32 {
        let d = self.delay.read_cubic(self.delay_samps);
        let v = x - g * d;
        self.delay.push(flush_denormal(v));
        flush_denormal(d + g * v)
    }
}

pub struct StudioReverb {
    sr: f32,
    mode_norm: f32,
    mode: usize,
    decay_norm: f32,
    predelay_norm: f32,
    damping_norm: f32,
    size_norm: f32,
    mod_depth_norm: f32,
    mix_norm: f32,
    bypass: bool,

    mix_sm: Smoother,
    predelay_sm: Smoother,

    predelay_l: DelayLine,
    predelay_r: DelayLine,
    // 6-tap Dragonfly / Freeverb3-style stereo Early Reflections
    er_delay_l: DelayLine,
    er_delay_r: DelayLine,
    er_lp_l: f32,
    er_lp_r: f32,
    diff_l: [AllpassDiffuser; 4],
    diff_r: [AllpassDiffuser; 4],

    // 8-line Hadamard FDN
    fdn_delays: [DelayLine; 8],
    fdn_damp_state: [f32; 8],
    fdn_dc_state: [f32; 8],
    fdn_lfo_phase: [f32; 8],

    // Spring-636 tank bandpass / tone shaping
    spring_hp_l: Biquad,
    spring_hp_r: Biquad,
    spring_lp_l: Biquad,
    spring_lp_r: Biquad,

    // Gated 80s Verb envelope gate state
    gate_env: f32,
    gate_gain: f32,
    gate_hold: u32,
}

impl Default for StudioReverb {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl StudioReverb {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let max_pd = ((0.135 * sr) as usize).max(256);
        let max_er = ((0.085 * sr) as usize).max(256);
        // Max FDN line length: ~74ms * 1.6 size + mod margin = ~130ms
        let max_fdn = ((0.145 * sr) as usize).max(512);

        let mut rev = Self {
            sr,
            mode_norm: 0.0,
            mode: 0,
            decay_norm: 0.50,
            predelay_norm: 0.15,
            damping_norm: 0.45,
            size_norm: 0.55,
            mod_depth_norm: 0.35,
            mix_norm: 0.30,
            bypass: false,
            mix_sm: Smoother::new(0.30, 12.0, sr),
            predelay_sm: Smoother::new(0.15 * 120.0, 25.0, sr),
            predelay_l: DelayLine::new(max_pd),
            predelay_r: DelayLine::new(max_pd),
            er_delay_l: DelayLine::new(max_er),
            er_delay_r: DelayLine::new(max_er),
            er_lp_l: 0.0,
            er_lp_r: 0.0,
            diff_l: [
                AllpassDiffuser::new(DIFF_TIMES_MS[0][0], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[0][1], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[0][2], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[0][3], sr),
            ],
            diff_r: [
                AllpassDiffuser::new(DIFF_TIMES_MS[1][0], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[1][1], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[1][2], sr),
                AllpassDiffuser::new(DIFF_TIMES_MS[1][3], sr),
            ],
            fdn_delays: [
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
                DelayLine::new(max_fdn),
            ],
            fdn_damp_state: [0.0; 8],
            fdn_dc_state: [0.0; 8],
            fdn_lfo_phase: [0.0, 0.78, 1.57, 2.35, 3.14, 3.92, 4.71, 5.49],
            spring_hp_l: Biquad::bypass(),
            spring_hp_r: Biquad::bypass(),
            spring_lp_l: Biquad::bypass(),
            spring_lp_r: Biquad::bypass(),
            gate_env: 0.0,
            gate_gain: 0.0,
            gate_hold: 0,
        };
        rev.update_voicing_filters();
        rev
    }

    fn update_voicing_filters(&mut self) {
        let sr = self.sr.max(8000.0);
        // Classic Spring-636 tank bandpass (~160 Hz .. 4.2 kHz)
        self.spring_hp_l
            .set_params(BiquadKind::HighPass, 165.0, 0.85, 0.0, sr);
        self.spring_hp_r
            .set_params(BiquadKind::HighPass, 165.0, 0.85, 0.0, sr);
        self.spring_lp_l
            .set_params(BiquadKind::LowPass, 4200.0, 1.15, 0.0, sr);
        self.spring_lp_r
            .set_params(BiquadKind::LowPass, 4200.0, 1.15, 0.0, sr);
    }

    fn rebuild_buffers(&mut self) {
        let sr = self.sr.max(8000.0);
        let max_pd = ((0.135 * sr) as usize).max(256);
        let max_er = ((0.085 * sr) as usize).max(256);
        let max_fdn = ((0.145 * sr) as usize).max(512);
        self.predelay_l = DelayLine::new(max_pd);
        self.predelay_r = DelayLine::new(max_pd);
        self.er_delay_l = DelayLine::new(max_er);
        self.er_delay_r = DelayLine::new(max_er);
        self.er_lp_l = 0.0;
        self.er_lp_r = 0.0;
        for k in 0..4 {
            self.diff_l[k] = AllpassDiffuser::new(DIFF_TIMES_MS[0][k], sr);
            self.diff_r[k] = AllpassDiffuser::new(DIFF_TIMES_MS[1][k], sr);
        }
        for d in &mut self.fdn_delays {
            *d = DelayLine::new(max_fdn);
        }
        self.fdn_damp_state = [0.0; 8];
        self.fdn_dc_state = [0.0; 8];
        self.update_voicing_filters();
    }

    /// Estimated reverb tail length in samples until -60 dB decay (0 when bypassed or dry).
    pub fn tail_samples(&self) -> usize {
        if self.bypass || self.mix_norm <= 1e-4 {
            return 0;
        }
        let predelay_sec = self.predelay_norm * 0.120;
        let decay_sec = match self.mode.min(3) {
            3 => 0.06 + self.decay_norm * 0.46 + 0.088,
            _ => 0.35 * (32.0_f32).powf(self.decay_norm),
        };
        ((predelay_sec + decay_sec) * self.sr).round().max(0.0) as usize
    }
}

impl VoltEffect for StudioReverb {
    fn id(&self) -> &'static str {
        "studio_reverb"
    }

    fn name(&self) -> &'static str {
        "8-Line Hadamard Studio Reverb"
    }

    fn family(&self) -> &'static str {
        "Space"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        &REVERB_CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "mode" => {
                self.mode_norm = v;
                self.mode = (v * 3.0).round() as usize;
            }
            "decay" => self.decay_norm = v,
            "predelay" => {
                self.predelay_norm = v;
                self.predelay_sm.set_target(v * 120.0);
            }
            "damping" => self.damping_norm = v,
            "size" => self.size_norm = v,
            "mod_depth" => self.mod_depth_norm = v,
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
            "decay" => Some(self.decay_norm),
            "predelay" => Some(self.predelay_norm),
            "damping" => Some(self.damping_norm),
            "size" => Some(self.size_norm),
            "mod_depth" => Some(self.mod_depth_norm),
            "mix" => Some(self.mix_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.mix_sm.set_time(12.0, self.sr);
        self.predelay_sm.set_time(25.0, self.sr);
        self.rebuild_buffers();
    }

    fn reset(&mut self) {
        self.mix_sm.snap(self.mix_norm);
        self.predelay_sm.snap(self.predelay_norm * 120.0);
        self.predelay_l.reset();
        self.predelay_r.reset();
        self.er_delay_l.reset();
        self.er_delay_r.reset();
        self.er_lp_l = 0.0;
        self.er_lp_r = 0.0;
        for d in &mut self.diff_l {
            d.reset();
        }
        for d in &mut self.diff_r {
            d.reset();
        }
        for d in &mut self.fdn_delays {
            d.reset();
        }
        self.fdn_damp_state = [0.0; 8];
        self.fdn_dc_state = [0.0; 8];
        self.spring_hp_l.reset();
        self.spring_hp_r.reset();
        self.spring_lp_l.reset();
        self.spring_lp_r.reset();
        self.gate_env = 0.0;
        self.gate_gain = 0.0;
        self.gate_hold = 0;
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
        let mode = self.mode.min(3);
        let base_times = FDN_TIMES_MS[mode];
        let size_scale = 0.55 + self.size_norm * 0.95; // 0.55x .. 1.50x

        // RT60 in seconds (0.35s .. 11.0s); Gated 80s uses rich dense tail before gate cutoff
        let rt60 = match mode {
            3 => 1.8 + self.decay_norm * 2.5,
            _ => 0.35 * (32.0_f32).powf(self.decay_norm),
        };

        // Per-line feedback gains computed from exact delay time & RT60
        let mut line_samps = [0.0_f32; 8];
        let mut line_gains = [0.0_f32; 8];
        for k in 0..8 {
            let t_sec = base_times[k] * size_scale * 0.001;
            line_samps[k] = (t_sec * sr).max(12.0);
            line_gains[k] = 10.0_f32.powf(-3.0 * t_sec / rt60).clamp(0.1, 0.992);
        }

        // 6-tap prime-spaced stereo Early Reflections timing & brightness
        let er_scale = 0.70 + self.size_norm * 0.55; // 0.70x .. 1.25x
        let max_er_samps = (0.082 * sr).max(32.0);
        let mut er_samps_l = [0.0_f32; 6];
        let mut er_samps_r = [0.0_f32; 6];
        for t in 0..6 {
            er_samps_l[t] = (ER_TIMES_MS[mode][0][t] * er_scale * 0.001 * sr).clamp(2.0, max_er_samps);
            er_samps_r[t] = (ER_TIMES_MS[mode][1][t] * er_scale * 0.001 * sr).clamp(2.0, max_er_samps);
        }
        let er_cut_hz = (ER_BRIGHTNESS_HZ[mode] * (1.0 - 0.35 * self.damping_norm))
            .clamp(800.0, sr * 0.44);
        let er_lp_a = (-TAU * er_cut_hz / sr).exp();
        let er_wet_g = ER_WET_MIX[mode];

        // Mode-specific input diffusion & HF damping
        let diff_g = match mode {
            0 => 0.62, // Concert Hall: smooth lush diffusion
            1 => 0.72, // Plate-140: high early density
            2 => 0.50, // Spring-636: dispersive chirp
            _ => 0.74, // Gated 80s: maximum burst density
        };
        let damp_hz = match mode {
            1 => 2200.0 * (8.5_f32).powf(1.0 - self.damping_norm), // Brighter plate
            2 => 1600.0 * (4.5_f32).powf(1.0 - self.damping_norm), // Darker spring
            _ => 1200.0 * (11.0_f32).powf(1.0 - self.damping_norm),
        };
        let damp_a = (-TAU * damp_hz.clamp(400.0, sr * 0.42) / sr).exp();
        let dc_a = 1.0 - (TAU * 25.0 / sr).min(0.05);

        // Per-line slight LFO rate spread for lush chorus tail
        const LFO_RATES: [f32; 8] = [0.41, 0.53, 0.67, 0.79, 0.91, 1.07, 1.19, 1.37];
        let mod_samps = self.mod_depth_norm * 0.0014 * sr; // up to +/- 1.4 ms

        // Gated 80s Verb timing: hold controlled by decay (60 ms .. 520 ms), snappy 22 ms release
        let gate_hold_samps = ((0.06 + self.decay_norm * 0.46) * sr) as u32;
        let gate_env_atk = 1.0 - (-1.0 / (0.0015 * sr).max(1.0)).exp();
        let gate_env_rel = 1.0 - (-1.0 / (0.045 * sr).max(1.0)).exp();
        let gate_open_c = 1.0 - (-1.0 / (0.002 * sr).max(1.0)).exp();
        let gate_close_c = 1.0 - (-1.0 / (0.022 * sr).max(1.0)).exp();

        for i in 0..n {
            let mix = self.mix_sm.next();
            let pd_samps = (self.predelay_sm.next() * 0.001 * sr).max(1.0);

            let dry_l = left[i];
            let dry_r = right[i];

            // Pre-delay
            self.predelay_l.push(dry_l);
            self.predelay_r.push(dry_r);
            let pd_l = self.predelay_l.read_cubic(pd_samps);
            let pd_r = self.predelay_r.read_cubic(pd_samps);

            // 6-tap prime-spaced stereo Early Reflections with opposite-wall cross-coupling
            self.er_delay_l.push(pd_l);
            self.er_delay_r.push(pd_r);
            let mut er_raw_l = 0.0_f32;
            let mut er_raw_r = 0.0_f32;
            for t in 0..6 {
                let g = ER_GAINS[t];
                let tl = self.er_delay_l.read_cubic(er_samps_l[t]);
                let tr = self.er_delay_r.read_cubic(er_samps_r[t]);
                if (t & 1) == 0 {
                    er_raw_l += tl * g;
                    er_raw_r += tr * g;
                } else {
                    // Alternating opposite-wall bounce for wide 3D stereo imaging
                    er_raw_l += (tl * 0.75 + tr * 0.25) * g;
                    er_raw_r += (tr * 0.75 + tl * 0.25) * g;
                }
            }
            self.er_lp_l = flush_denormal(er_raw_l * (1.0 - er_lp_a) + self.er_lp_l * er_lp_a);
            self.er_lp_r = flush_denormal(er_raw_r * (1.0 - er_lp_a) + self.er_lp_r * er_lp_a);
            let er_l = self.er_lp_l;
            let er_r = self.er_lp_r;

            // Feed pre-delayed signal enriched by early reflections into 4-stage all-pass diffusers
            let mut in_l = pd_l + er_l * 0.55;
            let mut in_r = pd_r + er_r * 0.55;
            for k in 0..4 {
                in_l = self.diff_l[k].tick(in_l, diff_g);
                in_r = self.diff_r[k].tick(in_r, diff_g);
            }

            // Read 8 modulated FDN lines + apply HF damping and DC high-pass
            let mut tap = [0.0_f32; 8];
            for k in 0..8 {
                self.fdn_lfo_phase[k] += TAU * LFO_RATES[k] / sr;
                if self.fdn_lfo_phase[k] >= TAU {
                    self.fdn_lfo_phase[k] -= TAU;
                }
                let d_samps = (line_samps[k] + self.fdn_lfo_phase[k].sin() * mod_samps).max(2.0);
                let raw = self.fdn_delays[k].read_cubic(d_samps);

                // 1-pole HF damping low-pass
                let damped = raw * (1.0 - damp_a) + self.fdn_damp_state[k] * damp_a;
                self.fdn_damp_state[k] = flush_denormal(damped);

                // 1-pole LF DC blocker inside loop
                self.fdn_dc_state[k] =
                    flush_denormal(self.fdn_dc_state[k] * dc_a + damped * (1.0 - dc_a));
                tap[k] = (damped - self.fdn_dc_state[k]) * line_gains[k];
            }

            // Stereo decorrelated output tap sum + direct Early Reflections blend
            let mut wet_l = (tap[0] + tap[2] - tap[4] + tap[6]) * 0.45 + er_l * er_wet_g;
            let mut wet_r = (tap[1] - tap[3] + tap[5] + tap[7]) * 0.45 + er_r * er_wet_g;

            // 8x8 Walsh-Hadamard feedback mixing matrix
            let mut fb = tap;
            hadamard8(&mut fb);

            // Inject diffused stereo input into the 8 FDN lines
            let inj_l = in_l * 0.35;
            let inj_r = in_r * 0.35;
            self.fdn_delays[0].push(flush_denormal(fb[0] + inj_l));
            self.fdn_delays[1].push(flush_denormal(fb[1] + inj_r));
            self.fdn_delays[2].push(flush_denormal(fb[2] + inj_l));
            self.fdn_delays[3].push(flush_denormal(fb[3] + inj_r));
            self.fdn_delays[4].push(flush_denormal(fb[4] - inj_l));
            self.fdn_delays[5].push(flush_denormal(fb[5] - inj_r));
            self.fdn_delays[6].push(flush_denormal(fb[6] + inj_r));
            self.fdn_delays[7].push(flush_denormal(fb[7] + inj_l));

            // Mode-specific post-voicing
            if mode == 2 {
                // Spring-636 resonant tank voicing + subtle driver warmth
                wet_l = fast_tanh(self.spring_lp_l.tick(self.spring_hp_l.tick(wet_l)) * 1.25);
                wet_r = fast_tanh(self.spring_lp_r.tick(self.spring_hp_r.tick(wet_r)) * 1.25);
            } else if mode == 3 {
                // Gated 80s Verb: dry-input-triggered reverb gate
                let peak = dry_l.abs().max(dry_r.abs());
                let ec = if peak > self.gate_env {
                    gate_env_atk
                } else {
                    gate_env_rel
                };
                self.gate_env = flush_denormal(self.gate_env + (peak - self.gate_env) * ec);

                if peak > 0.02 || self.gate_env > 0.012 {
                    self.gate_hold = gate_hold_samps;
                } else if self.gate_hold > 0 {
                    self.gate_hold -= 1;
                }

                let target = if self.gate_hold > 0 { 1.0 } else { 0.0 };
                let gc = if target > self.gate_gain {
                    gate_open_c
                } else {
                    gate_close_c
                };
                self.gate_gain = flush_denormal(self.gate_gain + (target - self.gate_gain) * gc);
                wet_l *= self.gate_gain * 1.35;
                wet_r *= self.gate_gain * 1.35;
            }

            left[i] = dry_l * (1.0 - mix) + wet_l * mix;
            right[i] = dry_r * (1.0 - mix) + wet_r * mix;
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn impulse_buffer(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0; n];
        let mut r = vec![0.0; n];
        l[0] = 0.8;
        r[0] = 0.8;
        (l, r)
    }

    #[test]
    fn tape_echo_stability_heads_and_bypass() {
        let mut echo = TapeEcho::new(48000.0);
        let (orig_l, orig_r) = impulse_buffer(2048);

        echo.set_control("bypass", 1.0);
        assert!(echo.bypassed());
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        echo.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        echo.set_control("bypass", 0.0);
        echo.set_control("time", 0.1);
        echo.set_control("feedback", 0.95);
        echo.set_control("wow_flutter", 0.7);
        echo.set_control("tape_sat", 0.8);
        for h in [0.0, 0.33, 0.67, 1.0] {
            echo.reset();
            echo.set_control("heads", h);
            let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
            echo.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 6.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 6.0));
        }
    }

    #[test]
    fn studio_reverb_all_modes_finite_and_bypass() {
        let mut rev = StudioReverb::new(48000.0);
        let (orig_l, orig_r) = impulse_buffer(8192);

        rev.set_bypassed(true);
        let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
        rev.process(&mut l, &mut r);
        assert_eq!(l, orig_l);
        assert_eq!(r, orig_r);

        rev.set_bypassed(false);
        rev.set_control("decay", 0.9);
        rev.set_control("mix", 0.6);
        for m in [0.0, 0.34, 0.67, 1.0] {
            rev.reset();
            rev.set_control("mode", m);
            let (mut l, mut r) = (orig_l.clone(), orig_r.clone());
            rev.process(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite() && x.abs() < 8.0));
            assert!(r.iter().all(|x| x.is_finite() && x.abs() < 8.0));
            // Verify reverb tail has non-zero energy
            let tail_energy: f32 = l[1024..].iter().map(|x| x * x).sum();
            assert!(tail_energy > 1e-6, "mode {m} had tail energy {tail_energy}");
        }
    }

    #[test]
    fn studio_reverb_early_reflections_3d_onset() {
        let sr = 48000.0;
        let mut rev = StudioReverb::new(sr);
        rev.set_control("predelay", 0.0);
        rev.set_control("decay", 0.6);
        rev.set_control("mix", 1.0);

        for m in [0.0, 0.34, 0.67, 1.0] {
            rev.reset();
            rev.set_control("mode", m);
            let mut l = vec![0.0_f32; 4096];
            let mut r = vec![0.0_f32; 4096];
            l[0] = 0.8; // Mono-left impulse to verify stereo ER decorrelation
            rev.process(&mut l, &mut r);

            let er_window = 2400; // First 50 ms
            let er_l: f32 = l[16..er_window].iter().map(|x| x * x).sum();
            let er_r: f32 = r[16..er_window].iter().map(|x| x * x).sum();
            assert!(
                er_l > 1e-5 && er_r > 1e-5,
                "mode {m} missing 3D stereo early reflections: L={er_l}, R={er_r}"
            );
        }
    }
}
