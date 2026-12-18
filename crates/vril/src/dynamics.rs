//! Studio Dynamics processor (Pulsar VM-COMP / 1176 / LA-2A / SSL VCA / Brickwall Limiter).
//! Pure zero-dependency Rust DSP with zero heap allocations in `process()`.

use crate::dsp::{db_to_lin, fast_tanh, flush_denormal, lin_to_db, Biquad, BiquadKind, DcBlocker, Smoother};
use crate::effect::{ControlGroup, ControlSpec, VoltEffect};

const MAX_LOOKAHEAD_SAMPLES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompTopology {
    VariMu,
    Fet1176,
    OptoLa2a,
    VcaGlue,
    Limiter,
    /// Dual-channel RMS/Peak 2150-style VCA compressor (Alesis 3630 clean-room topology).
    RmsVca3630,
}

impl CompTopology {
    pub fn from_norm(v: f32) -> Self {
        let idx = (v.clamp(0.0, 1.0) * 4.0).round() as usize;
        match idx {
            0 => Self::VariMu,
            1 => Self::Fet1176,
            2 => Self::OptoLa2a,
            3 => Self::VcaGlue,
            _ => Self::Limiter,
        }
    }

    pub fn to_norm(self) -> f32 {
        match self {
            Self::VariMu => 0.0,
            Self::Fet1176 => 0.25,
            Self::OptoLa2a => 0.5,
            Self::VcaGlue => 0.75,
            Self::Limiter | Self::RmsVca3630 => 1.0,
        }
    }
}

const CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("mode", "Topology", ControlGroup::Dynamics, 0.0, false, ""),
    ControlSpec::new("threshold", "Threshold", ControlGroup::Dynamics, 0.625, false, "dB"),
    ControlSpec::new("ratio", "Ratio", ControlGroup::Dynamics, 0.35, false, ":1"),
    ControlSpec::new("attack", "Attack", ControlGroup::Dynamics, 0.45, false, "ms"),
    ControlSpec::new("release", "Release", ControlGroup::Dynamics, 0.45, false, "ms"),
    ControlSpec::new("input_drive", "Input Drive", ControlGroup::Dynamics, 0.4, true, "dB"),
    ControlSpec::new("makeup", "Makeup", ControlGroup::Dynamics, 1.0 / 3.0, true, "dB"),
    ControlSpec::new("mix", "Mix", ControlGroup::Dynamics, 1.0, false, "%"),
    ControlSpec::new("hi_ratio", "Hi Ratio / Slam", ControlGroup::Dynamics, 0.0, false, ""),
    ControlSpec::new("link", "Stereo Link", ControlGroup::Dynamics, 1.0, false, "%"),
    ControlSpec::new("sc_hpf", "SC High-Pass", ControlGroup::Dynamics, 0.0, false, "Hz"),
    ControlSpec::new("sc_mid_freq", "SC Mid Freq", ControlGroup::Dynamics, 0.5, false, "Hz"),
    ControlSpec::new("sc_mid_gain", "SC Mid Gain", ControlGroup::Dynamics, 0.5, true, "dB"),
    ControlSpec::new("bypass", "Bypass", ControlGroup::Global, 0.0, false, ""),
];

#[inline]
fn norm_to_threshold_db(n: f32) -> f32 {
    -48.0 + n.clamp(0.0, 1.0) * 48.0
}

#[inline]
fn norm_to_ratio(n: f32) -> f32 {
    // 1.5:1 to 20:1 exponential curve
    1.5 * (20.0_f32 / 1.5).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn norm_to_attack_ms(n: f32) -> f32 {
    // 0.1 ms to 100 ms exponential curve
    0.1 * (1000.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn norm_to_release_ms(n: f32) -> f32 {
    // 10 ms to 1500 ms exponential curve
    10.0 * (150.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn norm_to_input_drive_db(n: f32) -> f32 {
    -12.0 + n.clamp(0.0, 1.0) * 30.0
}

#[inline]
fn norm_to_makeup_db(n: f32) -> f32 {
    -12.0 + n.clamp(0.0, 1.0) * 36.0
}

#[inline]
fn norm_to_sc_hpf_hz(n: f32) -> f32 {
    // 20 Hz to 500 Hz log-spaced
    20.0 * (25.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn norm_to_sc_mid_hz(n: f32) -> f32 {
    // 100 Hz to 6000 Hz log-spaced
    100.0 * (60.0_f32).powf(n.clamp(0.0, 1.0))
}

#[inline]
fn norm_to_sc_mid_gain_db(n: f32) -> f32 {
    -12.0 + n.clamp(0.0, 1.0) * 24.0
}

#[inline]
fn ms_to_coeff(ms: f32, sr: f32) -> f32 {
    let samples = (ms * 0.001 * sr.max(8000.0)).max(1.0);
    (-1.0 / samples).exp()
}

/// Per-channel envelope & topology memory state.
#[derive(Debug, Clone, Copy)]
struct DetectorState {
    /// Primary smoothed gain reduction in dB (<= 0.0).
    gr_db: f32,
    /// Secondary slow photoresistor / program-dependent memory in dB (<= 0.0).
    slow_gr_db: f32,
    /// T4B CdS optical cell deep-trap illumination memory in [0.0, 1.0].
    /// Charges slowly under sustained compression and lengthens the slow release tail (0.5..3.0 s).
    opto_mem: f32,
    /// Airwindows ButterComp2-inspired interleaved bipolar dual-bank gain registers.
    control_a_pos: f32,
    control_a_neg: f32,
    control_b_pos: f32,
    control_b_neg: f32,
    bc_last_gain: f32,
    bc_last_out: f32,
    bc_flip: bool,
}

impl Default for DetectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl DetectorState {
    fn new() -> Self {
        Self {
            gr_db: 0.0,
            slow_gr_db: 0.0,
            opto_mem: 0.0,
            control_a_pos: 1.0,
            control_a_neg: 1.0,
            control_b_pos: 1.0,
            control_b_neg: 1.0,
            bc_last_gain: 1.0,
            bc_last_out: 0.0,
            bc_flip: false,
        }
    }

    fn reset(&mut self) {
        self.gr_db = 0.0;
        self.slow_gr_db = 0.0;
        self.opto_mem = 0.0;
        self.control_a_pos = 1.0;
        self.control_a_neg = 1.0;
        self.control_b_pos = 1.0;
        self.control_b_neg = 1.0;
        self.bc_last_gain = 1.0;
        self.bc_last_out = 0.0;
        self.bc_flip = false;
    }
}

/// Fixed-size stack ring buffer for zero-allocation limiter lookahead.
#[derive(Debug, Clone)]
struct LookaheadBuf {
    buf: [f32; MAX_LOOKAHEAD_SAMPLES],
    write: usize,
}

impl LookaheadBuf {
    fn new() -> Self {
        Self {
            buf: [0.0; MAX_LOOKAHEAD_SAMPLES],
            write: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    fn push_and_read(&mut self, x: f32, delay_samples: usize) -> f32 {
        let d = delay_samples.min(MAX_LOOKAHEAD_SAMPLES - 1);
        self.buf[self.write] = x;
        let read_idx = (self.write + MAX_LOOKAHEAD_SAMPLES - d) % MAX_LOOKAHEAD_SAMPLES;
        self.write = (self.write + 1) % MAX_LOOKAHEAD_SAMPLES;
        self.buf[read_idx]
    }
}

pub struct StudioCompressor {
    sr: f32,

    // Normalized control values
    mode_norm: f32,
    threshold_norm: f32,
    ratio_norm: f32,
    attack_norm: f32,
    release_norm: f32,
    input_drive_norm: f32,
    makeup_norm: f32,
    mix_norm: f32,
    hi_ratio_norm: f32,
    link_norm: f32,
    sc_hpf_norm: f32,
    sc_mid_freq_norm: f32,
    sc_mid_gain_norm: f32,
    bypass: bool,

    // Decoded parameters
    topology: CompTopology,
    threshold_db: f32,
    ratio: f32,
    attack_ms: f32,
    release_ms: f32,
    sc_hpf_hz: f32,
    sc_mid_hz: f32,
    sc_mid_gain_db: f32,

    // Smoothers
    input_gain_sm: Smoother,
    makeup_gain_sm: Smoother,
    mix_sm: Smoother,

    // Sidechain EQ filters (L & R)
    sc_hpf_l: Biquad,
    sc_hpf_r: Biquad,
    sc_mid_l: Biquad,
    sc_mid_r: Biquad,

    // DC blockers for asymmetric tube saturation & bipolar Vari-Mu output transformer
    dc_l: DcBlocker,
    out_dc_l: DcBlocker,
    /// Sidechain level detectors (topology-specific ballistics ahead of the gain computer).
    lvl: [f32; 2],
    lvl_pos: [f32; 2],
    lvl_neg: [f32; 2],
    hold: [usize; 2],
    /// 1-sample post-GR feedback state for true feedback topologies (Fet1176, OptoLa2a, VariMu).
    fb_out: [f32; 2],
    dc_r: DcBlocker,
    out_dc_r: DcBlocker,

    // Detector states (L & R)
    det_l: DetectorState,
    det_r: DetectorState,

    // Limiter lookahead buffers (L & R)
    la_l: LookaheadBuf,
    la_r: LookaheadBuf,
    lookahead_samples: usize,

    // Telemetry
    last_gr_db_l: f32,
    last_gr_db_r: f32,
}

impl Default for StudioCompressor {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl StudioCompressor {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut c = Self {
            sr,
            mode_norm: 0.0,
            threshold_norm: 0.625,
            ratio_norm: 0.35,
            attack_norm: 0.45,
            release_norm: 0.45,
            input_drive_norm: 0.4,
            makeup_norm: 1.0 / 3.0,
            mix_norm: 1.0,
            hi_ratio_norm: 0.0,
            link_norm: 1.0,
            sc_hpf_norm: 0.0,
            sc_mid_freq_norm: 0.5,
            sc_mid_gain_norm: 0.5,
            bypass: false,
            topology: CompTopology::VariMu,
            threshold_db: norm_to_threshold_db(0.625),
            ratio: norm_to_ratio(0.35),
            attack_ms: norm_to_attack_ms(0.45),
            release_ms: norm_to_release_ms(0.45),
            sc_hpf_hz: norm_to_sc_hpf_hz(0.0),
            sc_mid_hz: norm_to_sc_mid_hz(0.5),
            sc_mid_gain_db: norm_to_sc_mid_gain_db(0.5),
            input_gain_sm: Smoother::new(1.0, 12.0, sr),
            makeup_gain_sm: Smoother::new(1.0, 12.0, sr),
            mix_sm: Smoother::new(1.0, 12.0, sr),
            sc_hpf_l: Biquad::bypass(),
            sc_hpf_r: Biquad::bypass(),
            sc_mid_l: Biquad::bypass(),
            sc_mid_r: Biquad::bypass(),
            dc_l: DcBlocker::new(sr),
            out_dc_l: DcBlocker::new(sr),
            lvl: [0.0; 2],
            lvl_pos: [0.0; 2],
            lvl_neg: [0.0; 2],
            hold: [0; 2],
            fb_out: [0.0; 2],
            dc_r: DcBlocker::new(sr),
            out_dc_r: DcBlocker::new(sr),
            det_l: DetectorState::default(),
            det_r: DetectorState::default(),
            la_l: LookaheadBuf::new(),
            la_r: LookaheadBuf::new(),
            lookahead_samples: ((0.0015 * sr) as usize).clamp(1, MAX_LOOKAHEAD_SAMPLES - 1),
            last_gr_db_l: 0.0,
            last_gr_db_r: 0.0,
        };
        c.update_sidechain_filters();
        c.sync_smoothers(true);
        c
    }

    pub fn topology(&self) -> CompTopology {
        self.topology
    }

    /// Select compressor topology directly (including `CompTopology::RmsVca3630`).
    pub fn set_topology(&mut self, topo: CompTopology) {
        self.topology = topo;
        self.mode_norm = topo.to_norm();
    }

    /// Returns the most recent gain reduction in negative dB for (Left, Right).
    pub fn last_gr_db(&self) -> (f32, f32) {
        (self.last_gr_db_l, self.last_gr_db_r)
    }

    /// Zero-allocation stereo compression driven by an external stereo sidechain key bus
    /// (`sc_left`, `sc_right`) — e.g. kick drum ducking bass or pads cleanly.
    pub fn process_with_sidechain(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        sc_left: &[f32],
        sc_right: &[f32],
    ) {
        self.process_inner(left, right, Some((sc_left, sc_right)));
    }

    /// Fills `out_db` with log-spaced 20 Hz .. 20 kHz sidechain EQ magnitude in dB.
    pub fn fill_sidechain_curve(&self, out_db: &mut [f32]) {
        let len = out_db.len();
        if len == 0 {
            return;
        }
        let denom = (len.saturating_sub(1)).max(1) as f32;
        for (i, slot) in out_db.iter_mut().enumerate() {
            let t = i as f32 / denom;
            let freq = 20.0 * (1000.0_f32).powf(t);
            let mag = self.sc_hpf_l.mag_response(freq, self.sr)
                * self.sc_mid_l.mag_response(freq, self.sr);
            *slot = lin_to_db(mag).clamp(-48.0, 24.0);
        }
    }

    fn update_sidechain_filters(&mut self) {
        self.sc_hpf_l
            .set_params(BiquadKind::HighPass, self.sc_hpf_hz, 0.7071, 0.0, self.sr);
        self.sc_hpf_r
            .set_params(BiquadKind::HighPass, self.sc_hpf_hz, 0.7071, 0.0, self.sr);
        self.sc_mid_l.set_params(
            BiquadKind::Peak,
            self.sc_mid_hz,
            1.0,
            self.sc_mid_gain_db,
            self.sr,
        );
        self.sc_mid_r.set_params(
            BiquadKind::Peak,
            self.sc_mid_hz,
            1.0,
            self.sc_mid_gain_db,
            self.sr,
        );
    }

    fn sync_smoothers(&mut self, snap: bool) {
        let in_g = db_to_lin(norm_to_input_drive_db(self.input_drive_norm));
        let mk_g = db_to_lin(norm_to_makeup_db(self.makeup_norm));
        let mx = self.mix_norm;
        if snap {
            self.input_gain_sm.snap(in_g);
            self.makeup_gain_sm.snap(mk_g);
            self.mix_sm.snap(mx);
        } else {
            self.input_gain_sm.set_target(in_g);
            self.makeup_gain_sm.set_target(mk_g);
            self.mix_sm.set_target(mx);
        }
    }

    /// Input stage tube / transformer saturation per topology.
    #[inline(always)]
    fn saturate_input(&self, x: f32, hi_ratio: bool, dc: &mut DcBlocker) -> f32 {
        // Headroom is set so THD at -6 dBFS lands near the published hardware specs:
        // vari-mu ~0.8% (H2-led), 1176 ~0.4%, LA-2A ~0.25% (H2-led), VCA bus < 0.03%.
        // Pushing Input Drive still walks each one into its own kind of saturation.
        match self.topology {
            CompTopology::VariMu => {
                // Dual-triode asymmetric warmth + transformer saturation
                let k = 1.6;
                let d = x / k;
                let asym = d + 0.10 * d * d;
                dc.tick(fast_tanh(asym) * k)
            }
            CompTopology::Fet1176 => {
                // FET input stage; All-Buttons-In adds extra grit & punch
                let k = if hi_ratio { 1.4 } else { 2.0 };
                let sat = fast_tanh(x / k) * k;
                if hi_ratio {
                    dc.tick(sat + 0.03 * sat * sat)
                } else {
                    sat
                }
            }
            CompTopology::OptoLa2a => {
                // Warm 12AX7 tube input stage (second harmonic first)
                let k = 2.6;
                let d = x / k;
                dc.tick(fast_tanh(d + 0.12 * d * d) * k)
            }
            CompTopology::VcaGlue | CompTopology::RmsVca3630 => {
                // Clean VCA bus / 2150 VCA, high headroom
                let k = 4.6;
                fast_tanh(x / k) * k
            }
            CompTopology::Limiter => {
                // Clean transparent front-end for brickwall limiting
                x
            }
        }
    }

    /// Static gain-reduction computer returning target GR in dB (<= 0.0).
    #[inline(always)]
    fn compute_target_gr_db(&self, level_db: f32, hi_ratio: bool) -> f32 {
        let thresh = self.threshold_db;
        match self.topology {
            CompTopology::VariMu => {
                // Strictly C^1-smooth progressive soft-knee vari-mu curve: ratio climbs smoothly
                // from 1.25 at knee onset (-half_k) toward base_ratio with zero kinks or corners.
                let knee = 12.0;
                let half_k = knee * 0.5;
                let over = level_db - thresh;
                if over <= -half_k {
                    0.0
                } else {
                    let base_ratio = if hi_ratio {
                        (self.ratio * 1.6).min(20.0)
                    } else {
                        self.ratio
                    }
                    .max(1.25);
                    let u = over + half_k; // strictly > 0 across knee and above-knee region
                    let eff_ratio = 1.25 + (base_ratio - 1.25) * (1.0 - (-u / 14.0).exp());
                    let slope = 1.0 - 1.0 / eff_ratio;
                    if over < half_k {
                        -slope * (u * u) / (2.0 * knee)
                    } else {
                        -slope * over
                    }
                }
            }
            CompTopology::Fet1176 => {
                // Punchy FET transfer; All-Buttons-In ("Slam!") engages aggressive 20:1 curve.
                // Slope is applied identically across knee and above-knee for strict C^1 continuity.
                let (eff_ratio, knee, slam_scale) = if hi_ratio {
                    (20.0, 2.5, 1.04)
                } else {
                    (self.ratio.max(2.0), 4.0, 1.0)
                };
                let half_k = knee * 0.5;
                let over = level_db - thresh;
                let slope = ((1.0 - 1.0 / eff_ratio) * slam_scale).min(0.995);
                if over <= -half_k {
                    0.0
                } else if over < half_k {
                    let x = over + half_k;
                    -slope * (x * x) / (2.0 * knee)
                } else {
                    -slope * over
                }
            }
            CompTopology::OptoLa2a => {
                // Smooth optical knee (Compress vs Limit via hi_ratio)
                let eff_ratio = if hi_ratio {
                    12.0
                } else {
                    self.ratio.clamp(2.5, 8.0)
                };
                let knee = 8.0;
                let half_k = knee * 0.5;
                let over = level_db - thresh;
                let slope = 1.0 - 1.0 / eff_ratio;
                if over <= -half_k {
                    0.0
                } else if over < half_k {
                    let x = over + half_k;
                    -slope * (x * x) / (2.0 * knee)
                } else {
                    -slope * over
                }
            }
            CompTopology::VcaGlue => {
                // Clean, crisp stereo bus glue
                let eff_ratio = if hi_ratio { 20.0 } else { self.ratio };
                let knee = 4.0;
                let half_k = knee * 0.5;
                let over = level_db - thresh;
                let slope = 1.0 - 1.0 / eff_ratio;
                if over <= -half_k {
                    0.0
                } else if over < half_k {
                    let x = over + half_k;
                    -slope * (x * x) / (2.0 * knee)
                } else {
                    -slope * over
                }
            }
            CompTopology::RmsVca3630 => {
                // 3630-style 2150 VCA: switchable Hard Knee (hi_ratio=false) vs Soft Knee (hi_ratio=true)
                let eff_ratio = self.ratio.clamp(1.0, 20.0);
                let knee = if hi_ratio { 6.0 } else { 0.5 };
                let half_k = knee * 0.5;
                let over = level_db - thresh;
                let slope = 1.0 - 1.0 / eff_ratio;
                if over <= -half_k {
                    0.0
                } else if over < half_k {
                    let x = over + half_k;
                    -slope * (x * x) / (2.0 * knee)
                } else {
                    -slope * over
                }
            }
            CompTopology::Limiter => {
                // Brickwall ceiling at threshold
                let over = level_db - thresh;
                if over <= 0.0 {
                    0.0
                } else {
                    -over
                }
            }
        }
    }

    /// Airwindows ButterComp2-inspired interleaved positive/negative half-wave bipolar
    /// dual-detector blended with progressive Vari-Mu tube warmth.
    /// Returns `(compressed_sample, gr_db)`.
    #[inline(always)]
    fn step_buttercomp_varimu(
        &self,
        det: &mut DetectorState,
        pos_level: f32,
        neg_level: f32,
        sat_x: f32,
        hi_ratio: bool,
        sr: f32,
    ) -> (f32, f32) {
        let target_pos_db = self.compute_target_gr_db(lin_to_db(pos_level), hi_ratio);
        let target_neg_db = self.compute_target_gr_db(lin_to_db(neg_level), hi_ratio);
        let target_pos = db_to_lin(target_pos_db).clamp(0.01, 1.0);
        let target_neg = db_to_lin(target_neg_db).clamp(0.01, 1.0);

        // Compensate time constants for 2-sample A/B interleaving
        let att_ms = (self.attack_ms.max(1.2)) * 0.5;
        let rel_ms = (self.release_ms.max(30.0)) * 0.5;
        let att_c = ms_to_coeff(att_ms, sr);
        let rel_c = ms_to_coeff(rel_ms, sr);

        det.bc_flip = !det.bc_flip;
        if det.bc_flip {
            let cp = if target_pos < det.control_a_pos { att_c } else { rel_c };
            let cn = if target_neg < det.control_a_neg { att_c } else { rel_c };
            det.control_a_pos = flush_denormal(cp * det.control_a_pos + (1.0 - cp) * target_pos);
            det.control_a_neg = flush_denormal(cn * det.control_a_neg + (1.0 - cn) * target_neg);
        } else {
            let cp = if target_pos < det.control_b_pos { att_c } else { rel_c };
            let cn = if target_neg < det.control_b_neg { att_c } else { rel_c };
            det.control_b_pos = flush_denormal(cp * det.control_b_pos + (1.0 - cp) * target_pos);
            det.control_b_neg = flush_denormal(cn * det.control_b_neg + (1.0 - cn) * target_neg);
        }

        // Interleaved dual-bank gain readout for positive & negative half-waves
        let (pos_g, neg_g) = if det.bc_flip {
            (
                0.65 * det.control_a_pos + 0.35 * det.control_b_pos,
                0.65 * det.control_a_neg + 0.35 * det.control_b_neg,
            )
        } else {
            (
                0.65 * det.control_b_pos + 0.35 * det.control_a_pos,
                0.65 * det.control_b_neg + 0.35 * det.control_a_neg,
            )
        };

        // Smooth polarity crossover around zero to eliminate half-wave switching discontinuities
        let pol = 0.5 + 0.5 * fast_tanh(sat_x * 24.0);
        let raw_g = (neg_g + (pos_g - neg_g) * pol).clamp(0.01, 1.0);

        // ButterComp2 2-sample interleaved gain smoothing + gentle quadratic cushion
        let g_avg = 0.5 * (raw_g + det.bc_last_gain);
        det.bc_last_gain = flush_denormal(raw_g);
        let g_smooth = (g_avg * (1.0 + 0.04 * (1.0 - g_avg) * (1.0 - g_avg))).clamp(0.01, 1.0);

        // Progressive Vari-Mu cubic warmth + gentle ButterComp2 output smoothing
        let comp_s = sat_x * g_smooth;
        let warm = comp_s - 0.018 * comp_s * comp_s * comp_s;
        let out = 0.92 * warm + 0.08 * det.bc_last_out;
        det.bc_last_out = flush_denormal(warm);

        let gr_db = lin_to_db(g_smooth).min(0.0);
        det.gr_db = flush_denormal(gr_db);
        (out, gr_db)
    }

    /// Advances one channel's envelope follower and returns smoothed GR in dB (<= 0.0).
    #[inline(always)]
    fn step_envelope(
        &self,
        det: &mut DetectorState,
        target_gr_db: f32,
        hi_ratio: bool,
        sr: f32,
    ) -> f32 {
        match self.topology {
            CompTopology::VariMu => {
                let att_ms = self.attack_ms.max(1.2);
                let rel_ms = self.release_ms.max(30.0);
                let a = ms_to_coeff(att_ms, sr);
                let r = ms_to_coeff(rel_ms, sr);
                let c = if target_gr_db < det.gr_db { a } else { r };
                det.gr_db = flush_denormal(c * det.gr_db + (1.0 - c) * target_gr_db);
                det.gr_db
            }
            CompTopology::Fet1176 => {
                // Ultra-fast attack (down to 20 us), program-dependent release
                let att_ms = if hi_ratio {
                    (self.attack_ms * 0.25).clamp(0.02, 4.0)
                } else {
                    (self.attack_ms * 0.35).clamp(0.02, 12.0)
                };
                // Program memory tracks sustained GR
                let mem_a = ms_to_coeff(35.0, sr);
                let mem_r = ms_to_coeff(self.release_ms * 2.5, sr);
                let mc = if target_gr_db < det.slow_gr_db {
                    mem_a
                } else {
                    mem_r
                };
                det.slow_gr_db = flush_denormal(mc * det.slow_gr_db + (1.0 - mc) * target_gr_db);

                // Deeper sustained GR slightly lengthens release (program-dependent)
                let sustain_factor = 1.0 + (-det.slow_gr_db / 18.0).clamp(0.0, 1.5);
                let rel_ms = (self.release_ms * 0.5 * sustain_factor).clamp(15.0, 1800.0);
                let a = ms_to_coeff(att_ms, sr);
                let r = ms_to_coeff(rel_ms, sr);
                let c = if target_gr_db < det.gr_db { a } else { r };
                det.gr_db = flush_denormal(c * det.gr_db + (1.0 - c) * target_gr_db);
                det.gr_db
            }
            CompTopology::OptoLa2a => {
                // Physical dual-stage T4B CdS optical cell:
                // - Fast initial recovery (~60 ms) from shallow CdS traps
                // - Illumination-duration-dependent deep-trap memory (`opto_mem` in 0..1)
                //   that lengthens the slow release tail across 0.5..3.0 s when compressed continuously.
                let att_ms = (self.attack_ms.max(2.5) * 1.2).min(40.0);
                let fast_rel_ms = (45.0 + 50.0 * self.release_norm).clamp(45.0, 95.0);

                // Update T4B deep-trap illumination memory (~450 ms charge, ~1.8 s dark decay)
                let illum_target = (-target_gr_db / 12.0).clamp(0.0, 1.0);
                let mem_c = if illum_target > det.opto_mem {
                    ms_to_coeff(450.0, sr)
                } else {
                    ms_to_coeff(1800.0, sr)
                };
                det.opto_mem = flush_denormal(mem_c * det.opto_mem + (1.0 - mem_c) * illum_target);

                let rel_scale = 0.35 + 0.65 * self.release_norm;
                let slow_rel_ms = (500.0 + 2500.0 * det.opto_mem.clamp(0.0, 1.0) * rel_scale)
                    .clamp(500.0, 3000.0);

                let a_fast = ms_to_coeff(att_ms, sr);
                let r_fast = ms_to_coeff(fast_rel_ms, sr);
                let cf = if target_gr_db < det.gr_db {
                    a_fast
                } else {
                    r_fast
                };
                det.gr_db = flush_denormal(cf * det.gr_db + (1.0 - cf) * target_gr_db);

                // Slow CdS tail charges gradually (~220 ms), so short transients barely load it
                let a_slow = ms_to_coeff(220.0, sr);
                let r_slow = ms_to_coeff(slow_rel_ms, sr);
                let cs = if target_gr_db < det.slow_gr_db {
                    a_slow
                } else {
                    r_slow
                };
                det.slow_gr_db = flush_denormal(cs * det.slow_gr_db + (1.0 - cs) * target_gr_db);

                // T4B cell clears 55..85% of GR via fast ~60 ms stage, holding 15..45% in the slow tail
                let slow_w = 0.15 + 0.30 * det.opto_mem;
                let blended = (1.0 - slow_w) * det.gr_db + slow_w * det.slow_gr_db;
                blended.min(det.gr_db)
            }
            CompTopology::VcaGlue | CompTopology::RmsVca3630 => {
                let a = ms_to_coeff(self.attack_ms.max(0.1), sr);
                let r = ms_to_coeff(self.release_ms.max(20.0), sr);
                let c = if target_gr_db < det.gr_db { a } else { r };
                det.gr_db = flush_denormal(c * det.gr_db + (1.0 - c) * target_gr_db);
                det.gr_db
            }
            CompTopology::Limiter => {
                // Attack spans the lookahead (GR is fully down when the peak leaves the delay)
                let a = ms_to_coeff(0.4, sr);
                let r = ms_to_coeff(self.release_ms.clamp(25.0, 800.0), sr);
                let c = if target_gr_db < det.gr_db { a } else { r };
                det.gr_db = flush_denormal(c * det.gr_db + (1.0 - c) * target_gr_db);
                det.gr_db
            }
        }
    }
}

impl VoltEffect for StudioCompressor {
    fn id(&self) -> &'static str {
        "studio_compressor"
    }

    fn name(&self) -> &'static str {
        "Studio Dynamics"
    }

    fn family(&self) -> &'static str {
        "Dynamics"
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f32) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "mode" => {
                self.mode_norm = v;
                self.topology = CompTopology::from_norm(v);
                true
            }
            "threshold" => {
                self.threshold_norm = v;
                self.threshold_db = norm_to_threshold_db(v);
                true
            }
            "ratio" => {
                self.ratio_norm = v;
                self.ratio = norm_to_ratio(v);
                true
            }
            "attack" => {
                self.attack_norm = v;
                self.attack_ms = norm_to_attack_ms(v);
                true
            }
            "release" => {
                self.release_norm = v;
                self.release_ms = norm_to_release_ms(v);
                true
            }
            "input_drive" => {
                self.input_drive_norm = v;
                self.input_gain_sm
                    .set_target(db_to_lin(norm_to_input_drive_db(v)));
                true
            }
            "makeup" => {
                self.makeup_norm = v;
                self.makeup_gain_sm
                    .set_target(db_to_lin(norm_to_makeup_db(v)));
                true
            }
            "mix" => {
                self.mix_norm = v;
                self.mix_sm.set_target(v);
                true
            }
            "hi_ratio" => {
                self.hi_ratio_norm = v;
                true
            }
            "link" => {
                self.link_norm = v;
                true
            }
            "sc_hpf" => {
                self.sc_hpf_norm = v;
                self.sc_hpf_hz = norm_to_sc_hpf_hz(v);
                self.update_sidechain_filters();
                true
            }
            "sc_mid_freq" => {
                self.sc_mid_freq_norm = v;
                self.sc_mid_hz = norm_to_sc_mid_hz(v);
                self.update_sidechain_filters();
                true
            }
            "sc_mid_gain" => {
                self.sc_mid_gain_norm = v;
                self.sc_mid_gain_db = norm_to_sc_mid_gain_db(v);
                self.update_sidechain_filters();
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
            "mode" => Some(self.mode_norm),
            "threshold" => Some(self.threshold_norm),
            "ratio" => Some(self.ratio_norm),
            "attack" => Some(self.attack_norm),
            "release" => Some(self.release_norm),
            "input_drive" => Some(self.input_drive_norm),
            "makeup" => Some(self.makeup_norm),
            "mix" => Some(self.mix_norm),
            "hi_ratio" => Some(self.hi_ratio_norm),
            "link" => Some(self.link_norm),
            "sc_hpf" => Some(self.sc_hpf_norm),
            "sc_mid_freq" => Some(self.sc_mid_freq_norm),
            "sc_mid_gain" => Some(self.sc_mid_gain_norm),
            "bypass" => Some(if self.bypass { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.input_gain_sm.set_time(12.0, self.sr);
        self.makeup_gain_sm.set_time(12.0, self.sr);
        self.mix_sm.set_time(12.0, self.sr);
        self.dc_l.set_sample_rate(self.sr);
        self.dc_r.set_sample_rate(self.sr);
        self.out_dc_l.set_sample_rate(self.sr);
        self.out_dc_r.set_sample_rate(self.sr);
        self.lookahead_samples = ((0.0015 * self.sr) as usize).clamp(1, MAX_LOOKAHEAD_SAMPLES - 1);
        self.update_sidechain_filters();
    }

    fn reset(&mut self) {
        self.sc_hpf_l.reset();
        self.sc_hpf_r.reset();
        self.sc_mid_l.reset();
        self.sc_mid_r.reset();
        self.dc_l.reset();
        self.out_dc_l.reset();
        self.lvl = [0.0; 2];
        self.lvl_pos = [0.0; 2];
        self.lvl_neg = [0.0; 2];
        self.hold = [0; 2];
        self.fb_out = [0.0; 2];
        self.dc_r.reset();
        self.out_dc_r.reset();
        self.det_l.reset();
        self.det_r.reset();
        self.la_l.reset();
        self.la_r.reset();
        self.last_gr_db_l = 0.0;
        self.last_gr_db_r = 0.0;
        self.sync_smoothers(true);
    }

    fn latency_samples(&self) -> usize {
        if !self.bypass && self.topology == CompTopology::Limiter {
            self.lookahead_samples
        } else {
            0
        }
    }

    fn bypassed(&self) -> bool {
        self.bypass
    }

    fn set_bypassed(&mut self, bypassed: bool) {
        self.bypass = bypassed;
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.process_inner(left, right, None);
    }
}

impl StudioCompressor {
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
        if self.bypass {
            self.last_gr_db_l = 0.0;
            self.last_gr_db_r = 0.0;
            return;
        }

        let hi_ratio = self.hi_ratio_norm > 0.5;
        let link = self.link_norm;
        let is_varimu = self.topology == CompTopology::VariMu;
        let is_limiter = self.topology == CompTopology::Limiter;
        // True feedback sidechain detection on classic analog topologies (1176, LA-2A, Vari-Mu);
        // feedforward detection on VCA bus glue and brickwall lookahead limiter.
        let is_feedback = matches!(
            self.topology,
            CompTopology::VariMu | CompTopology::Fet1176 | CompTopology::OptoLa2a
        );
        let ceil_lin = db_to_lin(self.threshold_db).max(1e-4);
        let sr = self.sr;
        // Level-detector ballistics (Giannoulis/Massberg/Reiss 2012; circuit references):
        //  VCA  -> true-RMS detector (dbx/SSL style), ~8 ms averaging
        //  Opto -> electroluminescent panel driven by the rectified signal, ~10 ms lamp lag
        //  FET  -> fast peak rectifier with a short hold-release so the GR does not ride
        //          individual waveform cycles (that ripple was 1-5% THD on bass)
        //  VariMu -> per-polarity peak-hold into the ButterComp-style bipolar core
        let rms_c = ms_to_coeff(8.0, sr);
        let lamp_rise = ms_to_coeff(1.5, sr);
        let lamp_fall = ms_to_coeff(10.0, sr);
        let pk_rel = ms_to_coeff(if hi_ratio { 9.0 } else { 14.0 }, sr);
        let vm_rel = ms_to_coeff(18.0, sr);
        let topo = self.topology;
        // Limiter: peak-hold across the 1.5 ms lookahead so the gain is already down when the
        // delayed peak arrives (no waveform clipping), then a smooth release.
        let la = self.lookahead_samples;
        let lim_rel = ms_to_coeff(self.release_ms.clamp(25.0, 800.0) * 0.25, sr);

        let mut peak_gr_l = 0.0_f32;
        let mut peak_gr_r = 0.0_f32;

        for i in 0..n {
            let dry_l = left[i];
            let dry_r = right[i];

            let in_gain = self.input_gain_sm.next();
            let mk_gain = self.makeup_gain_sm.next();
            let mix = self.mix_sm.next();

            // 1. Input drive & topology coloration
            let driven_l = dry_l * in_gain;
            let driven_r = dry_r * in_gain;
            let mut dc_l = self.dc_l;
            let mut dc_r = self.dc_r;
            let sat_l = self.saturate_input(driven_l, hi_ratio, &mut dc_l);
            let sat_r = self.saturate_input(driven_r, hi_ratio, &mut dc_r);
            self.dc_l = dc_l;
            self.dc_r = dc_r;

            // 2. Sidechain EQ (external key bus if provided; else feedback post-GR or feedforward input)
            let (det_in_l, det_in_r) = if let Some((sc_l_buf, sc_r_buf)) = ext_sc {
                (
                    sc_l_buf.get(i).copied().unwrap_or(0.0),
                    sc_r_buf.get(i).copied().unwrap_or(0.0),
                )
            } else if is_feedback {
                (self.fb_out[0], self.fb_out[1])
            } else {
                (sat_l, sat_r)
            };
            let sc_l = self.sc_mid_l.tick(self.sc_hpf_l.tick(det_in_l));
            let sc_r = self.sc_mid_r.tick(self.sc_hpf_r.tick(det_in_r));

            // 3-5. Topology detection, ballistics & audio gain stage
            let (mut wet_l, mut wet_r) = if is_varimu {
                // Airwindows ButterComp2-inspired interleaved bipolar Vari-Mu compression
                let hold = |st: &mut f32, x: f32| {
                    *st = if x > *st { x } else { flush_denormal(x + (*st - x) * vm_rel) };
                    *st
                };
                let pos_l = hold(&mut self.lvl_pos[0], sc_l.max(0.0));
                let neg_l = hold(&mut self.lvl_neg[0], (-sc_l).max(0.0));
                let pos_r = hold(&mut self.lvl_pos[1], sc_r.max(0.0));
                let neg_r = hold(&mut self.lvl_neg[1], (-sc_r).max(0.0));
                let pos_linked = pos_l.max(pos_r);
                let neg_linked = neg_l.max(neg_r);

                let det_pos_l = pos_l * (1.0 - link) + pos_linked * link;
                let det_neg_l = neg_l * (1.0 - link) + neg_linked * link;
                let det_pos_r = pos_r * (1.0 - link) + pos_linked * link;
                let det_neg_r = neg_r * (1.0 - link) + neg_linked * link;

                let mut state_l = self.det_l;
                let mut state_r = self.det_r;
                let (comp_l, gr_db_l) =
                    self.step_buttercomp_varimu(&mut state_l, det_pos_l, det_neg_l, sat_l, hi_ratio, sr);
                let (comp_r, gr_db_r) =
                    self.step_buttercomp_varimu(&mut state_r, det_pos_r, det_neg_r, sat_r, hi_ratio, sr);
                self.det_l = state_l;
                self.det_r = state_r;

                peak_gr_l = peak_gr_l.min(gr_db_l);
                peak_gr_r = peak_gr_r.min(gr_db_r);

                self.fb_out[0] = flush_denormal(comp_l);
                self.fb_out[1] = flush_denormal(comp_r);

                (comp_l * mk_gain, comp_r * mk_gain)
            } else {
                // Stereo link vs Dual Mono detection
                let mut det = |k: usize, x: f32| -> f32 {
                    let st = &mut self.lvl[k];
                    match topo {
                        CompTopology::VcaGlue | CompTopology::RmsVca3630 => {
                            *st = flush_denormal(x * x + (*st - x * x) * rms_c);
                            (2.0 * *st).sqrt() // sine-peak equivalent so thresholds read the same
                        }
                        CompTopology::OptoLa2a => {
                            let a = x.abs();
                            let c = if a > *st { lamp_rise } else { lamp_fall };
                            *st = flush_denormal(a + (*st - a) * c);
                            *st * 1.25
                        }
                        CompTopology::Fet1176 => {
                            let a = x.abs();
                            *st = if a > *st { a } else { flush_denormal(a + (*st - a) * pk_rel) };
                            *st
                        }
                        CompTopology::Limiter => {
                            let a = x.abs();
                            if a >= *st {
                                *st = a;
                                self.hold[k] = la + 1;
                            } else if self.hold[k] > 0 {
                                self.hold[k] -= 1;
                            } else {
                                *st = flush_denormal(a + (*st - a) * lim_rel);
                            }
                            *st
                        }
                        _ => x.abs(),
                    }
                };
                let abs_l = det(0, sc_l);
                let abs_r = det(1, sc_r);
                let linked = abs_l.max(abs_r);
                let det_l_lin = abs_l * (1.0 - link) + linked * link;
                let det_r_lin = abs_r * (1.0 - link) + linked * link;

                let det_l_db = lin_to_db(det_l_lin);
                let det_r_db = lin_to_db(det_r_lin);

                // Gain reduction computer + topology ballistics
                let target_gr_l = self.compute_target_gr_db(det_l_db, hi_ratio);
                let target_gr_r = self.compute_target_gr_db(det_r_db, hi_ratio);

                let mut state_l = self.det_l;
                let mut state_r = self.det_r;
                let gr_db_l = self.step_envelope(&mut state_l, target_gr_l, hi_ratio, sr);
                let gr_db_r = self.step_envelope(&mut state_r, target_gr_r, hi_ratio, sr);
                self.det_l = state_l;
                self.det_r = state_r;

                peak_gr_l = peak_gr_l.min(gr_db_l);
                peak_gr_r = peak_gr_r.min(gr_db_r);

                let gr_lin_l = db_to_lin(gr_db_l);
                let gr_lin_r = db_to_lin(gr_db_r);

                // Audio path (with lookahead & soft-clip ceiling for Limiter)
                if is_limiter {
                    let d_l = self.la_l.push_and_read(sat_l, self.lookahead_samples);
                    let d_r = self.la_r.push_and_read(sat_r, self.lookahead_samples);
                    let lim_l = d_l * gr_lin_l;
                    let lim_r = d_r * gr_lin_r;
                    // Brickwall safety that only touches what slips past the ceiling
                    // (the old full-range tanh added ~7% THD to everything at the ceiling)
                    let safe = |y: f32| -> f32 {
                        let a = y.abs();
                        let k = 0.94 * ceil_lin;
                        if a <= k {
                            y
                        } else {
                            let w = ceil_lin - k;
                            y.signum() * (k + w * fast_tanh((a - k) / w))
                        }
                    };
                    let safe_l = safe(lim_l);
                    let safe_r = safe(lim_r);
                    (safe_l * mk_gain, safe_r * mk_gain)
                } else {
                    let post_l = sat_l * gr_lin_l;
                    let post_r = sat_r * gr_lin_r;
                    self.fb_out[0] = flush_denormal(post_l);
                    self.fb_out[1] = flush_denormal(post_r);
                    (post_l * mk_gain, post_r * mk_gain)
                }
            };

            // Subtle output transformer polish on analog topologies (transformer also blocks
            // any residual DC from bipolar Vari-Mu half-wave compression)
            if matches!(self.topology, CompTopology::VariMu | CompTopology::OptoLa2a) {
                wet_l = 3.0 * fast_tanh(wet_l * (1.0 / 3.0));
                wet_r = 3.0 * fast_tanh(wet_r * (1.0 / 3.0));
                if is_varimu {
                    wet_l = self.out_dc_l.tick(wet_l);
                    wet_r = self.out_dc_r.tick(wet_r);
                }
            }

            // 6. Parallel NY compression mix
            left[i] = dry_l * (1.0 - mix) + wet_l * mix;
            right[i] = dry_r * (1.0 - mix) + wet_r * mix;
        }

        self.last_gr_db_l = peak_gr_l;
        self.last_gr_db_r = peak_gr_r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::PI;

    #[test]
    fn compressor_applies_gain_reduction_across_all_topologies() {
        let sr = 48000.0;
        for (idx, expected_topo) in [
            CompTopology::VariMu,
            CompTopology::Fet1176,
            CompTopology::OptoLa2a,
            CompTopology::VcaGlue,
            CompTopology::Limiter,
        ]
        .iter()
        .enumerate()
        {
            let mut comp = StudioCompressor::new(sr);
            comp.set_control("mode", idx as f32 / 4.0);
            assert_eq!(comp.topology(), *expected_topo);
            // Threshold = -24 dB (norm = 0.5), Ratio high, fast attack
            comp.set_control("threshold", 0.5);
            comp.set_control("ratio", 0.7);
            comp.set_control("attack", 0.1);
            comp.set_control("release", 0.3);
            comp.set_control("makeup", 1.0 / 3.0); // 0 dB
            comp.set_control("mix", 1.0);

            let n = 4096;
            let mut l = vec![0.0; n];
            let mut r = vec![0.0; n];
            for i in 0..n {
                let s = 0.8 * (2.0 * PI * 440.0 * i as f32 / sr).sin();
                l[i] = s;
                r[i] = s;
            }
            comp.process(&mut l, &mut r);

            let (gr_l, gr_r) = comp.last_gr_db();
            assert!(
                gr_l < -3.0 && gr_r < -3.0,
                "topology {:?} should reduce gain significantly, got ({}, {})",
                expected_topo,
                gr_l,
                gr_r
            );
            // Output RMS in tail should be lower than input RMS
            let out_rms: f32 =
                (l[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
            let in_rms = 0.8 * core::f32::consts::FRAC_1_SQRT_2;
            assert!(
                out_rms < in_rms * 0.75,
                "topology {:?} out_rms {} not reduced vs in_rms {}",
                expected_topo,
                out_rms,
                in_rms
            );
        }
    }

    #[test]
    fn sidechain_curve_reflects_hpf_and_mid_bell() {
        let mut comp = StudioCompressor::new(48000.0);
        // Set SC HPF to ~200 Hz and SC mid bell to +12 dB at ~1 kHz
        comp.set_control("sc_hpf", 0.72);
        comp.set_control("sc_mid_freq", 0.56);
        comp.set_control("sc_mid_gain", 1.0); // +12 dB

        let mut curve = [0.0_f32; 64];
        comp.fill_sidechain_curve(&mut curve);

        // Low end (20 Hz, index 0) should be strongly attenuated by HPF
        assert!(
            curve[0] < -15.0,
            "expected strong low-end attenuation at 20 Hz, got {} dB",
            curve[0]
        );
        // Mid peak around ~1 kHz should show a strong positive boost
        let max_db = curve.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_db > 9.0,
            "expected > +9 dB mid bell boost in sidechain curve, got {} dB",
            max_db
        );
        // High end (20 kHz, last bin) should return close to 0 dB
        assert!(
            curve[63].abs() < 2.0,
            "expected ~0 dB at 20 kHz, got {} dB",
            curve[63]
        );
    }

    #[test]
    fn dual_mono_vs_stereo_link_behaves_correctly() {
        let sr = 48000.0;
        let mut comp = StudioCompressor::new(sr);
        comp.set_control("mode", CompTopology::VcaGlue.to_norm());
        comp.set_control("threshold", 0.5); // -24 dB
        comp.set_control("ratio", 0.8);
        comp.set_control("attack", 0.05);
        comp.set_control("link", 0.0); // Dual Mono

        let n = 2048;
        let mut l: Vec<f32> = (0..n)
            .map(|i| 0.9 * (2.0 * PI * 300.0 * i as f32 / sr).sin())
            .collect();
        let mut r = vec![0.0_f32; n];
        comp.process(&mut l, &mut r);
        let (gr_l, gr_r) = comp.last_gr_db();
        assert!(gr_l < -6.0, "left channel should compress: {}", gr_l);
        assert!(gr_r.abs() < 0.05, "silent right channel should have ~0 GR in dual mono: {}", gr_r);

        // Now enable stereo link
        comp.reset();
        comp.set_control("link", 1.0);
        let mut l2: Vec<f32> = (0..n)
            .map(|i| 0.9 * (2.0 * PI * 300.0 * i as f32 / sr).sin())
            .collect();
        let mut r2 = vec![0.0_f32; n];
        comp.process(&mut l2, &mut r2);
        let (gr_l2, gr_r2) = comp.last_gr_db();
        assert!(
            (gr_l2 - gr_r2).abs() < 0.01 && gr_r2 < -6.0,
            "stereo linked channels should share identical GR: ({}, {})",
            gr_l2,
            gr_r2
        );
    }

    #[test]
    fn varimu_buttercomp_interleaved_bipolar_smoothness() {
        let sr = 48000.0;
        let mut comp = StudioCompressor::new(sr);
        comp.set_control("mode", CompTopology::VariMu.to_norm());
        comp.set_control("threshold", 0.5); // -24 dB
        comp.set_control("ratio", 0.65);
        comp.set_control("attack", 0.15);
        comp.set_control("release", 0.35);
        comp.set_control("mix", 1.0);

        // Asymmetric waveform (fundamental + 2nd harmonic) exercises pos/neg half-waves independently
        let n = 4096;
        let mut l = vec![0.0; n];
        let mut r = vec![0.0; n];
        for i in 0..n {
            let ph = 2.0 * PI * 220.0 * i as f32 / sr;
            let s = 0.65 * ph.sin() + 0.25 * (2.0 * ph).cos();
            l[i] = s;
            r[i] = s;
        }
        comp.process(&mut l, &mut r);

        assert!(l.iter().all(|x| x.is_finite() && x.abs() < 4.0));
        let (gr_l, gr_r) = comp.last_gr_db();
        assert!(gr_l < -3.0 && gr_r < -3.0, "expected Vari-Mu GR, got ({gr_l}, {gr_r})");
    }

    #[test]
    fn opto_la2a_t4b_dual_stage_memory_releases_slower_after_sustained_burst() {
        let sr = 48000.0_f32;
        let measure_residual_gr = |burst_ms: f32| -> f32 {
            let mut comp = StudioCompressor::new(sr);
            comp.set_control("mode", CompTopology::OptoLa2a.to_norm());
            comp.set_control("threshold", 0.50); // -24 dBFS
            comp.set_control("ratio", 0.60);
            comp.set_control("attack", 0.20);
            comp.set_control("release", 0.40);
            comp.set_control("mix", 1.0);
            comp.reset();

            let n_burst = ((burst_ms * 0.001 * sr) as usize).max(64);
            let n_tail = (0.180 * sr) as usize; // 180 ms quiet recovery window
            let mut l = vec![0.0_f32; n_burst];
            for (i, s) in l.iter_mut().enumerate() {
                *s = 0.85 * (2.0 * PI * 500.0 * i as f32 / sr).sin();
            }
            let mut r = l.clone();
            comp.process(&mut l, &mut r);

            // Process 180 ms of silence in 64-sample blocks and read final block's GR
            let mut tail_l = vec![0.0_f32; n_tail];
            let mut tail_r = vec![0.0_f32; n_tail];
            for pos in (0..n_tail).step_by(64) {
                let end = (pos + 64).min(n_tail);
                comp.process(&mut tail_l[pos..end], &mut tail_r[pos..end]);
            }
            comp.last_gr_db().0
        };

        let gr_after_short = measure_residual_gr(50.0); // 50 ms transient burst
        let gr_after_long = measure_residual_gr(1500.0); // 1.5 s sustained loud burst
        assert!(
            gr_after_long < gr_after_short - 1.5,
            "OptoLa2a T4B should retain significantly more GR after 1.5 s sustained burst ({gr_after_long:.2} dB) than 50 ms transient ({gr_after_short:.2} dB)"
        );
    }

    #[test]
    fn fet1176_and_varimu_transfer_curves_are_c1_smooth() {
        let sr = 48000.0_f32;
        let step_db = 0.05_f32;

        for (topo, hi_ratio) in [
            (CompTopology::Fet1176, false),
            (CompTopology::Fet1176, true),
            (CompTopology::VariMu, false),
            (CompTopology::VariMu, true),
        ] {
            let mut comp = StudioCompressor::new(sr);
            comp.set_control("mode", topo.to_norm());
            comp.set_control("threshold", 0.625); // -18 dB
            comp.set_control("ratio", 0.55);

            let mut prev_gr = comp.compute_target_gr_db(-48.0, hi_ratio);
            let mut prev_slope = 0.0_f32;
            let mut lvl = -48.0 + step_db;
            while lvl <= 12.0 {
                let gr = comp.compute_target_gr_db(lvl, hi_ratio);
                assert!(gr.is_finite() && gr <= 0.0);
                // Monotonic non-increasing GR and bounded first-order jump (zero step discontinuities)
                let delta = gr - prev_gr;
                assert!(
                    delta <= 1e-5,
                    "{topo:?} (hi_ratio={hi_ratio}) non-monotonic at {lvl:.2} dB: {prev_gr} -> {gr}"
                );
                let slope = delta / step_db;
                assert!(
                    slope >= -1.05,
                    "{topo:?} (hi_ratio={hi_ratio}) step jump at {lvl:.2} dB: slope={slope:.4}"
                );
                // Derivative continuity: |slope - prev_slope| stays small (no C^1 corner jumps)
                let d_slope = (slope - prev_slope).abs();
                assert!(
                    d_slope < 0.08,
                    "{topo:?} (hi_ratio={hi_ratio}) derivative discontinuity at {lvl:.2} dB: prev_slope={prev_slope:.4}, slope={slope:.4}"
                );
                prev_gr = gr;
                prev_slope = slope;
                lvl += step_db;
            }
        }
    }

    #[test]
    fn external_sidechain_pulse_ducks_quiet_main_signal() {
        let sr = 48000.0_f32;
        let mut comp = StudioCompressor::new(sr);
        comp.set_control("mode", CompTopology::VcaGlue.to_norm());
        comp.set_control("threshold", 0.50); // -24 dBFS
        comp.set_control("ratio", 0.85);
        comp.set_control("attack", 0.05);
        comp.set_control("release", 0.25);
        comp.set_control("makeup", 1.0 / 3.0); // 0 dB
        comp.set_control("mix", 1.0);
        comp.reset();

        // Quiet steady pad (-34 dBFS, well below -24 dBFS threshold -> 0 dB GR without sidechain)
        let n = 4096usize;
        let quiet_amp = 0.02_f32;
        let main_ref: Vec<f32> = (0..n)
            .map(|i| quiet_amp * (2.0 * PI * 330.0 * i as f32 / sr).sin())
            .collect();

        // 1. With silent sidechain -> main signal is untouched
        let (mut l_dry, mut r_dry) = (main_ref.clone(), main_ref.clone());
        let sc_silent = vec![0.0_f32; n];
        comp.process_with_sidechain(&mut l_dry, &mut r_dry, &sc_silent, &sc_silent);
        let rms_unducked: f32 =
            (l_dry[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
        assert!(comp.last_gr_db().0 > -0.1, "silent sidechain should apply ~0 dB GR");

        // 2. With loud external kick/pulse sidechain (-1 dBFS) -> ducks quiet main signal cleanly
        comp.reset();
        let (mut l_duck, mut r_duck) = (main_ref.clone(), main_ref.clone());
        let sc_loud: Vec<f32> = (0..n)
            .map(|i| 0.90 * (2.0 * PI * 80.0 * i as f32 / sr).sin())
            .collect();
        comp.process_with_sidechain(&mut l_duck, &mut r_duck, &sc_loud, &sc_loud);
        let rms_ducked: f32 =
            (l_duck[n / 2..].iter().map(|x| x * x).sum::<f32>() / (n / 2) as f32).sqrt();
        let duck_db = lin_to_db(rms_ducked / rms_unducked.max(1e-12));
        assert!(
            duck_db < -6.0 && comp.last_gr_db().0 < -6.0,
            "loud external sidechain should duck quiet main signal by >6 dB, got {duck_db:.2} dB (GR={:.2} dB)",
            comp.last_gr_db().0
        );
    }

    #[test]
    fn rms_vca_3630_compresses_cleanly() {
        let mut comp = StudioCompressor::new(48_000.0);
        comp.set_topology(CompTopology::RmsVca3630);
        comp.set_control("threshold", 0.4);
        comp.set_control("ratio", 0.6);
        let mut l = [0.7_f32; 2048];
        let mut r = [0.7_f32; 2048];
        for i in 0..2048 {
            let s = 0.7 * (2.0 * PI * 100.0 * i as f32 / 48_000.0).sin();
            l[i] = s;
            r[i] = s;
        }
        comp.process(&mut l, &mut r);
        assert!(l.iter().all(|x| x.is_finite()));
        assert!(comp.last_gr_db().0 < -1.0);
    }
}
