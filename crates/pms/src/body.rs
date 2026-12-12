//! Instrument body and room-facing radiation as a bank of modes, plus the
//! sympathetic open strings that the bridge keeps ringing.
//!
//! Every mode is a damped resonance (frequency, Q) that radiates with its own
//! complex strength toward the mid and side of the microphone pair, so the two
//! channels differ per harmonic the way a directional radiator does. The mode
//! tables (`body_modes.rs`) are identified from the bridge-force-to-sound
//! transfer of the reference instruments.

use crate::bowed_string::InstrumentKind;
use crate::dsp::{midi_to_hz, Biquad, DelayLine, OnePole, TWO_PI};

pub const MAX_MODES: usize = 64;

/// One body mode in continuous-time form: impulse response
/// `exp(-pi f t / q) * (a cos(wd t) + c sin(wd t))` for mid (`m`) and side (`s`).
#[derive(Clone, Copy)]
pub struct Mode {
    pub f: f32,
    pub q: f32,
    pub m: [f32; 2],
    pub s: [f32; 2],
}

pub struct BodyTable {
    pub modes: &'static [Mode],
    /// Direct (massless) path gains for mid and side.
    pub direct: [f32; 2],
}

include!("body_modes.rs");

pub fn body_table(kind: InstrumentKind, section: bool) -> &'static BodyTable {
    match (kind, section) {
        (InstrumentKind::Violin, false) => &SOLO_VIOLIN,
        (InstrumentKind::Viola, false) => &SOLO_VIOLA,
        (InstrumentKind::Cello, false) => &SOLO_CELLO,
        (InstrumentKind::Bass, false) => &SOLO_BASS,
        (InstrumentKind::Violin, true) => &SEC_VIOLIN,
        (InstrumentKind::Viola, true) => &SEC_VIOLA,
        (InstrumentKind::Cello, true) => &SEC_CELLO,
        (InstrumentKind::Bass, true) => &SEC_BASS,
    }
}

/// Changes to the wooden box itself (wear): all neutral by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyWear {
    /// Open seams and a wandering sound post: modes drift and lose Q, 0..1.
    pub seams: f64,
    /// Something loose (seam, fingerboard, fine tuner) buzzes against the plate, 0..1.
    pub buzz: f64,
    pub seed: u64,
}

impl Default for BodyWear {
    fn default() -> Self {
        Self { seams: 0.0, buzz: 0.0, seed: 1 }
    }
}

pub struct ViolinBody {
    fs: f64,
    kind: InstrumentKind,
    table: &'static BodyTable,
    size: f64,
    n: usize,
    a1: [f64; MAX_MODES],
    a2: [f64; MAX_MODES],
    cm: [[f64; 2]; MAX_MODES],
    cs: [[f64; 2]; MAX_MODES],
    /// Per-mode 1st-order spherical harmonic radiation weights (monopole W, front X, up Z);
    /// lateral dipole Y is driven by `cs`.
    rad_w: [f64; MAX_MODES],
    rad_x: [f64; MAX_MODES],
    rad_z: [f64; MAX_MODES],
    w1: [f64; MAX_MODES],
    w2: [f64; MAX_MODES],
    direct: [f64; 2],
    // Bridge mute and low-mid fullness
    mute_shelf: [Biquad; 2],
    mute_peak: [Biquad; 2],
    full: [Biquad; 2],
    mute_gain: f64,
    last: (f64, f64),
    buzz: f64,
    buzz_lp: OnePole,
    buzz_state: f64,
}

impl ViolinBody {
    pub fn new(fs: f64, kind: InstrumentKind, body_size_scale: f64) -> Self {
        Self::with_table(fs, kind, body_table(kind, false), body_size_scale)
    }

    pub fn with_table(fs: f64, kind: InstrumentKind, table: &'static BodyTable, body_size_scale: f64) -> Self {
        let mut buzz_lp = OnePole::new();
        buzz_lp.set_cutoff(fs, 2500.0);
        let mut b = Self {
            fs,
            kind,
            table,
            size: body_size_scale,
            n: table.modes.len().min(MAX_MODES),
            a1: [0.0; MAX_MODES],
            a2: [0.0; MAX_MODES],
            cm: [[0.0; 2]; MAX_MODES],
            cs: [[0.0; 2]; MAX_MODES],
            rad_w: [1.0; MAX_MODES],
            rad_x: [0.0; MAX_MODES],
            rad_z: [0.0; MAX_MODES],
            w1: [0.0; MAX_MODES],
            w2: [0.0; MAX_MODES],
            direct: [table.direct[0] as f64, table.direct[1] as f64],
            mute_shelf: [Biquad::bypass(); 2],
            mute_peak: [Biquad::bypass(); 2],
            full: [Biquad::bypass(); 2],
            mute_gain: 1.0,
            last: (-1.0, -1.0),
            buzz: 0.0,
            buzz_lp,
            buzz_state: 0.0,
        };
        b.set_wear(BodyWear::default());
        b.update_controls(0.5, 0.5, 0.0);
        b
    }

    /// (Re)build the mode filters. A smaller `size` raises every mode.
    pub fn set_wear(&mut self, w: BodyWear) {
        let t = 1.0 / self.fs;
        let mut z = w.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rnd = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        for (i, md) in self.table.modes.iter().take(self.n).enumerate() {
            let (dev_f, dev_q) = (rnd(), rnd());
            let f = (md.f as f64 / self.size * (1.0 + 0.06 * w.seams * dev_f)).clamp(20.0, 0.45 * self.fs);
            let q = (md.q as f64 * (1.0 - 0.6 * w.seams * dev_q.abs())).max(1.5);
            let alpha = std::f64::consts::PI * f / q;
            let wd = (TWO_PI * f).powi(2) - alpha * alpha;
            let wd = wd.max(1.0).sqrt();
            let r = (-alpha * t).exp();
            let (c, s) = ((wd * t).cos(), (wd * t).sin());
            self.a1[i] = -2.0 * r * c;
            self.a2[i] = r * r;
            for (dst, src) in [(&mut self.cm[i], md.m), (&mut self.cs[i], md.s)] {
                // tables are scaled for 48 kHz
                let k = 48_000.0 * t;
                let (a, cc) = (src[0] as f64 * k, src[1] as f64 * k);
                dst[0] = a;
                dst[1] = r * (-a * c + cc * s);
            }
            // Frequency-dependent 3D multipole directivity (normalized by body size):
            // A0 (~280 Hz violin) is omnidirectional (W); B1-/B1+ (~450-1400 Hz) radiates
            // front-back dipole (X) + lateral f-hole (Y); >1.8 kHz beams off the top plate (+X/+Z).
            let f_norm = f / self.kind.body_scale().max(0.2);
            let omni = 1.0 / (1.0 + (f_norm / 460.0).powi(2));
            let beam = 1.0 - omni;
            let sign_z = if i % 2 == 0 { 1.0 } else { -0.65 };
            self.rad_w[i] = 0.38 + 0.62 * omni;
            self.rad_x[i] = 0.25 + 0.70 * beam;
            self.rad_z[i] = (0.15 + 0.55 * beam) * sign_z;
        }
        self.buzz = w.buzz;
    }

    /// `brightness` is kept for API compatibility (the string owns it now).
    pub fn update_controls(&mut self, _brightness: f64, fullness: f64, sordino: f64) {
        if (fullness - self.last.0).abs() < 1e-5 && (sordino - self.last.1).abs() < 1e-5 {
            return;
        }
        self.last = (fullness, sordino);
        let sc = self.kind.body_scale();
        let s = sordino.clamp(0.0, 1.0);
        // A mute is mass on the bridge: the bridge hill drops in frequency and
        // everything above it is shielded from the body.
        let shelf = Biquad::high_shelf(self.fs, (1700.0 * sc.powf(0.6)).clamp(500.0, 2500.0) * (1.0 - 0.3 * s), 0.8, -15.0 * s);
        let peak = Biquad::peaking(self.fs, (1050.0 * sc.powf(0.6)).clamp(300.0, 1400.0) * (1.0 - 0.2 * s), 1.4, 5.0 * s.sqrt() * s.min(0.5) * 2.0);
        let full = Biquad::peaking(self.fs, (420.0 * sc).clamp(75.0, 500.0), 1.0, (fullness.clamp(0.0, 1.0) - 0.5) * 12.0);
        for ch in 0..2 {
            self.mute_shelf[ch].set_coeffs_from(shelf);
            self.mute_peak[ch].set_coeffs_from(peak);
            self.full[ch].set_coeffs_from(full);
        }
        self.mute_gain = 1.0 - 0.2 * s;
    }

    /// Bridge force in, (mid, side) sound pressure out.
    #[inline]
    pub fn process_ms(&mut self, x: f64) -> (f64, f64) {
        let (mut m, mut s) = (self.direct[0] * x, self.direct[1] * x);
        for i in 0..self.n {
            let w = x - self.a1[i] * self.w1[i] - self.a2[i] * self.w2[i];
            m += self.cm[i][0] * w + self.cm[i][1] * self.w1[i];
            s += self.cs[i][0] * w + self.cs[i][1] * self.w1[i];
            self.w2[i] = self.w1[i];
            self.w1[i] = w;
        }
        if self.buzz > 0.0 {
            // A loose part lifts off on one half of the plate motion and lands with a tick.
            let thr = 0.004 / (0.05 + self.buzz);
            let gap = (m - thr).max(0.0);
            let hit = self.buzz_lp.process(gap - self.buzz_state);
            self.buzz_state = gap;
            m += self.buzz * 2.5 * hit;
            s += self.buzz * 1.2 * hit;
        }
        let g = self.mute_gain;
        let m = self.full[0].process(self.mute_peak[0].process(self.mute_shelf[0].process(m * g)));
        let s = self.full[1].process(self.mute_peak[1].process(self.mute_shelf[1].process(s * g)));
        (m, s)
    }

    #[inline]
    pub fn process_stereo(&mut self, bridge_force: f64) -> (f64, f64) {
        let (m, s) = self.process_ms(bridge_force);
        (m + s, m - s)
    }

    /// Bridge force in, 4-channel 1st-order spherical harmonic `[W, X, Y, Z]` acoustic
    /// radiation out (compatible with VRIL `Radiator4` / 3D Image-Source stages).
    #[inline]
    pub fn process_radiator4(&mut self, x: f64) -> [f64; 4] {
        let mut rw = self.direct[0] * x * 0.85;
        let mut rx = self.direct[0] * x * 0.45;
        let mut ry = self.direct[1] * x;
        let mut rz = self.direct[0] * x * 0.25;
        for i in 0..self.n {
            let w = x - self.a1[i] * self.w1[i] - self.a2[i] * self.w2[i];
            let m_i = self.cm[i][0] * w + self.cm[i][1] * self.w1[i];
            let s_i = self.cs[i][0] * w + self.cs[i][1] * self.w1[i];
            rw += m_i * self.rad_w[i];
            rx += m_i * self.rad_x[i];
            ry += s_i;
            rz += m_i * self.rad_z[i];
            self.w2[i] = self.w1[i];
            self.w1[i] = w;
        }
        let g = self.mute_gain;
        let rw = self.full[0].process(self.mute_peak[0].process(self.mute_shelf[0].process(rw * g)));
        let ry = self.full[1].process(self.mute_peak[1].process(self.mute_shelf[1].process(ry * g)));
        [rw, rx * g, ry, rz * g]
    }

    /// Exact discrete-time modal transfer magnitude `|H(f)|` of the body at `freq_hz`.
    pub fn transfer_mag_at(&self, freq_hz: f64) -> f64 {
        let w = TWO_PI * (freq_hz.clamp(20.0, 0.48 * self.fs)) / self.fs;
        let (s1, c1) = (-w).sin_cos();
        let (s2, c2) = (-2.0 * w).sin_cos();
        let (mut re_m, mut im_m) = (self.direct[0], 0.0);
        let (mut re_s, mut im_s) = (self.direct[1], 0.0);
        for i in 0..self.n {
            let dr = 1.0 + self.a1[i] * c1 + self.a2[i] * c2;
            let di = self.a1[i] * s1 + self.a2[i] * s2;
            let inv = 1.0 / (dr * dr + di * di).max(1e-12);
            let nm_r = self.cm[i][0] + self.cm[i][1] * c1;
            let nm_i = self.cm[i][1] * s1;
            re_m += (nm_r * dr + nm_i * di) * inv;
            im_m += (nm_i * dr - nm_r * di) * inv;
            let ns_r = self.cs[i][0] + self.cs[i][1] * c1;
            let ns_i = self.cs[i][1] * s1;
            re_s += (ns_r * dr + ns_i * di) * inv;
            im_s += (ns_i * dr - ns_r * di) * inv;
        }
        (re_m * re_m + im_m * im_m + 0.5 * (re_s * re_s + im_s * im_s)).sqrt()
    }

    /// Weighted harmonic RMS body transfer gain for a note at fundamental `f0_hz`
    /// (used for two-way passive bridge-admittance loading).
    pub fn modal_rms_gain(&self, f0_hz: f64) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for h in 1..=6 {
            let fh = f0_hz * h as f64;
            if fh >= 0.45 * self.fs {
                break;
            }
            // Helmholtz bowed-string power falls ~1/h^2 across harmonics.
            let wt = 1.0 / ((h * h) as f64);
            let m = self.transfer_mag_at(fh);
            num += wt * m * m;
            den += wt;
        }
        if den <= 0.0 {
            1.0
        } else {
            (num / den).sqrt().max(1e-4)
        }
    }

    pub fn reset(&mut self) {
        self.w1 = [0.0; MAX_MODES];
        self.w2 = [0.0; MAX_MODES];
        for ch in 0..2 {
            self.mute_shelf[ch].reset();
            self.mute_peak[ch].reset();
            self.full[ch].reset();
        }
        self.buzz_state = 0.0;
    }
}

/// The four open strings, driven through the bridge by whatever is being played.
pub struct SympatheticStrings {
    delays: [DelayLine; 4],
    lps: [OnePole; 4],
    d_samples: [f64; 4],
    gain: [f64; 4],
    /// Strings damped by the left hand or being bowed themselves (0 = free, 1 = damped).
    pub damp: [f64; 4],
}

impl SympatheticStrings {
    pub fn new(fs: f64, kind: InstrumentKind) -> Self {
        let open = kind.open_midi();
        let max_len = (fs / 26.0) as usize + 16;
        let mut s = Self {
            delays: std::array::from_fn(|_| DelayLine::new(max_len)),
            lps: [OnePole::new(); 4],
            d_samples: [0.0; 4],
            gain: [0.0; 4],
            damp: [0.0; 4],
        };
        s.tune(fs, open, [0.0; 4]);
        s
    }

    /// Retune (slipped pegs detune the sympathetic strings too).
    pub fn tune(&mut self, fs: f64, open_midi: [f64; 4], cents: [f64; 4]) {
        for i in 0..4 {
            let hz = midi_to_hz(open_midi[i] + cents[i] / 100.0);
            self.lps[i].set_cutoff(fs, (hz * 18.0).min(0.4 * fs));
            self.d_samples[i] = (fs / hz - self.lps[i].phase_delay(fs, hz)).max(2.0);
            // free decay of an open string: about 3 sqrt(f) dB per second
            self.gain[i] = 10f64.powf(-3.0 * hz.sqrt() / hz / 20.0);
        }
    }

    #[inline]
    pub fn process(&mut self, bridge_in: f64) -> f64 {
        let mut sum = 0.0;
        for i in 0..4 {
            let g = self.gain[i] * (1.0 - 0.5 * self.damp[i]);
            let y = self.lps[i].process(self.delays[i].read_cubic(self.d_samples[i])) * g;
            self.delays[i].write(y + bridge_in);
            sum += y;
        }
        sum
    }

    pub fn reset(&mut self) {
        for d in &mut self.delays {
            d.clear();
        }
        for lp in &mut self.lps {
            lp.reset();
        }
    }
}
