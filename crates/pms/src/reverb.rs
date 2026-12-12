//! Stereo Early Reflections + 8-channel modulated Hadamard Feedback Delay
//! Network (FDN) modelling a warm wooden concert room / stage ambience.

use crate::dsp::{Biquad, DelayLine, OnePole, TWO_PI};

const N_FDN: usize = 8;

// Mutually prime base delay lengths in ms for dense, metallic-free tail
const FDN_BASE_MS: [f64; N_FDN] = [23.1, 29.7, 37.3, 43.9, 53.1, 61.7, 71.3, 83.9];

// Early reflection tap times (ms) and stereo gains modelling a wood stage
const ER_TAPS: [(f64, f64, f64); 8] = [
    (4.3, 0.42, 0.18),
    (7.1, 0.20, 0.40),
    (11.4, -0.34, 0.24),
    (15.8, 0.22, -0.32),
    (21.2, 0.26, 0.16),
    (27.5, -0.18, 0.25),
    (34.1, 0.19, -0.17),
    (41.8, -0.14, -0.18),
];

pub struct StageAmbience {
    fs: f64,
    er_l: DelayLine,
    er_r: DelayLine,
    fdn_delays: [DelayLine; N_FDN],
    fdn_lps: [OnePole; N_FDN],
    fdn_hp: Biquad,
    air_lp_l: OnePole,
    air_lp_r: OnePole,
    last_room_pressure: f64,
    lfo_phase: [f64; N_FDN],
    lfo_rate: [f64; N_FDN],
    pub amount: f64,          // 0.0 (dry) .. 1.0 (lush hall)
    pub room_size: f64,       // 0.3 .. 1.5
    pub damping: f64,         // 0.0 (bright) .. 1.0 (warm/absorbed)
    pub source_angle: f64,    // -1.0 (left) .. +1.0 (right)
    pub source_distance: f64, // 0.0 (close) .. 1.0 (far)
    pub mic_spread: f64,      // 0.0 (mono) .. 1.0 (wide stereo)
}

impl StageAmbience {
    pub fn new(fs: f64) -> Self {
        let max_er = (fs * 0.08) as usize + 16;
        let max_fdn = (fs * 0.16) as usize + 32;

        let fdn_delays = std::array::from_fn(|_| DelayLine::new(max_fdn));
        let mut fdn_lps = [OnePole::new(); N_FDN];
        for lp in &mut fdn_lps {
            lp.set_cutoff(fs, 4800.0);
        }

        let mut lfo_phase = [0.0; N_FDN];
        let mut lfo_rate = [0.0; N_FDN];
        for i in 0..N_FDN {
            lfo_phase[i] = i as f64 * 0.79;
            lfo_rate[i] = 0.21 + i as f64 * 0.067;
        }

        let mut s = Self {
            fs,
            er_l: DelayLine::new(max_er),
            er_r: DelayLine::new(max_er),
            fdn_delays,
            fdn_lps,
            fdn_hp: Biquad::highpass(fs, 110.0, 0.707),
            air_lp_l: OnePole::new(),
            air_lp_r: OnePole::new(),
            last_room_pressure: 0.0,
            lfo_phase,
            lfo_rate,
            amount: 0.45,
            room_size: 0.85,
            damping: 0.52,
            source_angle: 0.0,
            source_distance: 0.30,
            mic_spread: 0.70,
        };
        s.update();
        s
    }

    pub fn update(&mut self) {
        let fc = 9000.0 * (1.0 - 0.72 * self.damping.clamp(0.0, 1.0));
        for lp in &mut self.fdn_lps {
            lp.set_cutoff(self.fs, fc);
        }
        // Distance-dependent ISO-style air absorption on direct/early field
        let dist = self.source_distance.clamp(0.0, 1.0);
        let air_fc = (18_500.0 / (1.0 + 1.8 * dist)).clamp(3800.0, 18_500.0);
        self.air_lp_l.set_cutoff(self.fs, air_fc);
        self.air_lp_r.set_cutoff(self.fs, air_fc);
    }

    /// Band-limited acoustic room pressure from the previous sample (for cross-instrument
    /// sympathetic string coupling).
    #[inline]
    pub fn last_room_pressure(&self) -> f64 {
        self.last_room_pressure
    }

    #[inline]
    pub fn process_stereo(&mut self, in_l: f64, in_r: f64) -> (f64, f64) {
        if self.amount <= 1e-4 {
            return (in_l, in_r);
        }

        let size = self.room_size.clamp(0.35, 1.5);
        self.er_l.write(in_l);
        self.er_r.write(in_r);

        // 1. Pose-dependent Stereo Early Reflections (angle shifts left/right wall delays & gains;
        //    distance shifts pre-delay and direct-to-reflection ratio).
        let ang = self.source_angle.clamp(-1.0, 1.0);
        let dist = self.source_distance.clamp(0.0, 1.0);
        let mut er_out_l = 0.0;
        let mut er_out_r = 0.0;
        for (idx, &(ms, gl, gr)) in ER_TAPS.iter().enumerate() {
            let wall_shift = if idx % 2 == 0 { -ang * 1.8 } else { ang * 1.8 };
            let d_l = ((ms * size + wall_shift + dist * 2.5) * 0.001 * self.fs).max(2.0);
            let d_r = ((ms * size - wall_shift + dist * 2.5) * 0.001 * self.fs).max(2.0);
            let g_ang_l = (1.0 - 0.22 * ang).clamp(0.55, 1.35);
            let g_ang_r = (1.0 + 0.22 * ang).clamp(0.55, 1.35);
            er_out_l += self.er_l.read_cubic(d_l) * gl * g_ang_l;
            er_out_r += self.er_r.read_cubic(d_r) * gr * g_ang_r;
        }
        er_out_l *= 0.42;
        er_out_r *= 0.42;

        // 2. 8-channel modulated Hadamard FDN tail (stereo-preserving L/R injection)
        let in_l_fdn = in_l + er_out_l * 0.25;
        let in_r_fdn = in_r + er_out_r * 0.25;
        let mono_hp = self.fdn_hp.process(0.5 * (in_l_fdn + in_r_fdn));
        let side_in = 0.5 * (in_l_fdn - in_r_fdn);
        let feedback = 0.64 + 0.24 * (size - 0.35).clamp(0.0, 1.15) / 1.15;

        let mut x = [0.0; N_FDN];
        for i in 0..N_FDN {
            self.lfo_phase[i] += TWO_PI * self.lfo_rate[i] / self.fs;
            if self.lfo_phase[i] >= TWO_PI {
                self.lfo_phase[i] -= TWO_PI;
            }
            let mod_samp = 3.5 * self.lfo_phase[i].sin();
            let d = (FDN_BASE_MS[i] * 0.001 * size * self.fs + mod_samp).max(4.0);
            x[i] = self.fdn_lps[i].process(self.fdn_delays[i].read_cubic(d));
        }

        // Fast 8-point orthonormal Hadamard mixing matrix (1 / sqrt(8))
        let mixed = hadamard8(x);
        for i in 0..N_FDN {
            // Even lines favor Left, odd lines favor Right -> natural stereo hall bloom
            let ch_in = if i % 2 == 0 {
                mono_hp + side_in * 0.65
            } else {
                -(mono_hp - side_in * 0.65)
            };
            self.fdn_delays[i].write(mixed[i] * feedback + ch_in * 0.28);
        }

        let tail_l = (x[0] - x[2] + x[4] - x[6]) * 0.32;
        let tail_r = (x[1] - x[3] + x[5] - x[7]) * 0.32;

        // 2D stage positioning: angle pans dry signal, distance shifts dry/wet balance and
        // applies ISO air absorption, mic_spread scales stereo width via M/S matrix.
        let air_l = self.air_lp_l.process(in_l);
        let air_r = self.air_lp_r.process(in_r);
        let wet = (self.amount * (0.65 + 0.55 * dist)).clamp(0.0, 1.0);
        let dry = ((1.0 - 0.35 * wet) * (1.0 - 0.30 * dist)).max(0.35);

        let pan_ang = (ang + 1.0) * 0.25 * std::f64::consts::PI;
        let dry_l = air_l * pan_ang.cos() * 1.41421356 * dry;
        let dry_r = air_r * pan_ang.sin() * 1.41421356 * dry;

        self.last_room_pressure = 0.25 * (er_out_l + er_out_r + tail_l + tail_r) * wet;

        let raw_l = dry_l + (er_out_l * 0.55 + tail_l * 0.65) * wet;
        let raw_r = dry_r + (er_out_r * 0.55 + tail_r * 0.65) * wet;

        let mid = 0.5 * (raw_l + raw_r);
        let side = 0.5 * (raw_l - raw_r) * self.mic_spread.clamp(0.0, 1.25);
        (mid + side, mid - side)
    }
}

#[inline]
fn hadamard8(mut a: [f64; 8]) -> [f64; 8] {
    // 3-stage butterfly
    for i in (0..8).step_by(2) {
        let u = a[i];
        let v = a[i + 1];
        a[i] = u + v;
        a[i + 1] = u - v;
    }
    for i in (0..8).step_by(4) {
        for j in 0..2 {
            let u = a[i + j];
            let v = a[i + j + 2];
            a[i + j] = u + v;
            a[i + j + 2] = u - v;
        }
    }
    for j in 0..4 {
        let u = a[j];
        let v = a[j + 4];
        a[j] = u + v;
        a[j + 4] = u - v;
    }
    let scale = 1.0 / (8.0_f64).sqrt();
    for v in &mut a {
        *v *= scale;
    }
    a
}
