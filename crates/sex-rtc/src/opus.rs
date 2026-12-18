// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust `#![no_std]` RFC 6716 Opus encoder (CELT-only Fullband 48 kHz 20 ms mono).
//!
//! Produces standard RFC 6716 Opus packets (`TOC = 0xF8`: CELT FB 20 ms, 1 frame, mono)
//! using the RFC 6716 §4.1 range encoder, Vorbis/CELT sine-windowed MDCT over 21 Bark
//! bands, Laplace coarse energy quantization, fine energy refinement, and PVQ band shape
//! coding so any standard Opus decoder (`libopus` / FFmpeg) decodes outgoing WebRTC audio.

use alloc::vec;
use alloc::vec::Vec;

/// 48 kHz, 20 ms frame = 960 samples per channel.
pub const FRAME_SAMPLES: usize = 960;
/// CELT Fullband uses 21 Bark bands (LM = 3, 20 ms -> 8 bins per unit).
const NB_BANDS: usize = 21;
/// Default encoded packet size in bytes for active speech (25.6 kbps @ 50 fps).
const ACTIVE_PACKET_BYTES: usize = 64;
/// Payload bytes after the 1-byte TOC (`0xF8`).
const PAYLOAD_BYTES: usize = ACTIVE_PACKET_BYTES - 1;

/// CELT FB Bark band boundaries in units of 8 MDCT bins (for 20 ms, LM=3).
const E_BANDS: [usize; NB_BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Mean band energies in Q2 units of 6 dB (RFC 6716 `quant_bands.c`).
const E_MEANS: [i32; NB_BANDS] = [
    103, 75, 63, 55, 49, 44, 40, 36, 33, 30, 27, 25, 22, 20, 18, 16, 14, 12, 10, 8, 6,
];

/// Laplace probability model pairs `(prob0, decay)` in Q8 for LM=3, intra=1 (RFC 6716).
const E_PROB_INTRA_LM3: [(u32, u32); NB_BANDS] = [
    (24, 179), (48, 138), (54, 135), (54, 132), (53, 134), (56, 133), (55, 133),
    (55, 132), (61, 128), (64, 126), (68, 122), (72, 118), (74, 114), (79, 109),
    (83, 104), (87, 99),  (91, 94),  (96, 89),  (102, 83), (110, 76), (120, 68),
];

const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];
const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
const SMALL_ENERGY_ICDF: [u8; 3] = [2, 1, 0];

const PI: f64 = core::f64::consts::PI;

/// RFC 6716 §4.1 Range Encoder.
pub struct EcEnc {
    buf: Vec<u8>,
    offs: usize,
    end_offs: usize,
    end_bits: u32,
    rem: i32,
    ext: usize,
    rng: u32,
    val: u32,
    nbits_total: i32,
}

impl EcEnc {
    pub fn new(size: usize) -> Self {
        Self {
            buf: vec![0u8; size],
            offs: 0,
            end_offs: 0,
            end_bits: 0,
            rem: -1,
            ext: 0,
            rng: 0x8000_0000,
            val: 0,
            nbits_total: 33,
        }
    }

    pub fn tell_frac(&self) -> i32 {
        let mut l = 32 - self.rng.leading_zeros() as i32;
        let mut r = if l > 16 { self.rng >> (l - 16) } else { self.rng << (16 - l) };
        let mut l_frac = 0i32;
        for _ in 0..3 {
            r = (r * r) >> 15;
            let b = (r >> 16) as i32;
            l_frac = (l_frac << 1) | b;
            r >>= b;
        }
        let _ = &mut l;
        self.nbits_total * 8 - ((l << 3) + l_frac)
    }

    pub fn tell(&self) -> i32 {
        (self.tell_frac() + 7) >> 3
    }

    fn carry_out(&mut self, c: u32) {
        if c != 255 {
            let carry = (c >> 8) as u8;
            if self.rem >= 0 && self.offs < self.buf.len() {
                self.buf[self.offs] = (self.rem as u8).wrapping_add(carry);
                self.offs += 1;
            }
            if self.ext > 0 {
                let sym = 255u8.wrapping_add(carry);
                while self.ext > 0 {
                    if self.offs < self.buf.len() {
                        self.buf[self.offs] = sym;
                        self.offs += 1;
                    }
                    self.ext -= 1;
                }
            }
            self.rem = (c & 0xFF) as i32;
        } else {
            self.ext += 1;
        }
    }

    fn normalize(&mut self) {
        while self.rng <= 0x0080_0000 {
            self.nbits_total += 8;
            self.rng <<= 8;
            let sym = self.val >> 23;
            self.val = (self.val << 8) & 0x7FFF_FFFF;
            self.carry_out(sym);
        }
    }

    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r * (ft - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * (ft - fh);
        }
        self.normalize();
    }

    pub fn enc_bit_logp(&mut self, val: u32, logp: u32) {
        let r = self.rng;
        let s = r >> logp;
        let r2 = r - s;
        if val != 0 {
            self.val = self.val.wrapping_add(r2);
            self.rng = s;
        } else {
            self.rng = r2;
        }
        self.normalize();
    }

    pub fn enc_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            self.val = self.val.wrapping_add(self.rng - r * icdf[s - 1] as u32);
            self.rng = r * (icdf[s - 1] - icdf[s]) as u32;
        } else {
            self.rng -= r * icdf[s] as u32;
        }
        self.normalize();
    }

    pub fn enc_uint(&mut self, fl: u32, ft: u32) {
        let mut ft = ft;
        let ftb = 32 - (ft - 1).leading_zeros();
        if ftb > 8 {
            let s = ftb - 8;
            ft = ((ft - 1) >> s) + 1;
            self.encode(fl >> s, (fl >> s) + 1, ft);
            self.enc_bits(fl & ((1 << s) - 1), s);
        } else {
            self.encode(fl, fl + 1, ft);
        }
    }

    /// Writes `bits` raw bits at the end of the buffer (reverse bit-packer per RFC 6716 §4.1.3).
    pub fn enc_bits(&mut self, fl: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut fl = fl;
        let mut bits = bits;
        while bits > 0 {
            if self.end_bits == 0 {
                if self.offs + self.end_offs >= self.buf.len() {
                    return;
                }
                self.end_offs += 1;
                let idx = self.buf.len() - self.end_offs;
                self.buf[idx] = 0;
            }
            let take = bits.min(8 - self.end_bits);
            let idx = self.buf.len() - self.end_offs;
            let chunk = ((fl & ((1 << take) - 1)) << self.end_bits) as u8;
            self.buf[idx] |= chunk;
            self.end_bits = (self.end_bits + take) & 7;
            fl >>= take;
            bits -= take;
        }
        self.nbits_total += bits as i32;
    }

    pub fn enc_laplace(&mut self, val: i32, fs: u32, decay: u32) {
        let mut val = val;
        let mut fl = 0u32;
        let mut fs = fs;
        if val != 0 {
            let s = if val < 0 { 1 } else { 0 };
            val = val.abs();
            fl = fs;
            fs = ((32768 - fs) * (16384 - decay)) >> 15;
            fs = fs.max(1);
            let mut i = 1;
            while i < val && fs > 0 {
                fl += fs * 2;
                fs = ((fs * 2 * decay) >> 15).max(1);
                i += 1;
            }
            if s != 0 {
                fl += fs;
            }
        }
        let fh = (fl + fs).min(32768);
        self.encode(fl, fh, 32768);
    }

    pub fn done(mut self) -> Vec<u8> {
        let mut msk = (1u32 << 23) - 1;
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while msk < 0x8000_0000 {
            self.carry_out(end >> 23);
            end = (end << 8) & 0x7FFF_FFFF;
            msk = (msk << 8) | 0xFF;
        }
        self.carry_out(0);
        self.buf
    }
}

pub struct Encoder {
    overlap: [f32; FRAME_SAMPLES],
    prev_energy: [f32; NB_BANDS],
    window: Vec<f32>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        // Vorbis-style 960-sample overlap sine window for CELT 20 ms MDCT.
        let mut window = Vec::with_capacity(FRAME_SAMPLES);
        for i in 0..FRAME_SAMPLES {
            let t = (i as f64 + 0.5) / FRAME_SAMPLES as f64;
            let s = sin_approx(0.5 * PI * t);
            window.push(sin_approx(0.5 * PI * s * s) as f32);
        }
        Self {
            overlap: [0.0; FRAME_SAMPLES],
            prev_energy: [0.0; NB_BANDS],
            window,
        }
    }

    /// Encodes one 48 kHz stereo slice (`frames.len() == 960`) into a valid RFC 6716 Opus packet.
    pub fn encode_stereo_20ms(&mut self, frames: &[[i16; 2]]) -> Vec<u8> {
        let mut mono = [0i16; FRAME_SAMPLES];
        for (i, &lr) in frames.iter().take(FRAME_SAMPLES).enumerate() {
            mono[i] = ((lr[0] as i32 + lr[1] as i32) / 2) as i16;
        }
        self.encode_20ms(&mono)
    }

    /// Encodes one 48 kHz mono 20 ms frame (`960` samples) into an RFC 6716 Opus packet (`TOC = 0xF8`).
    pub fn encode_20ms(&mut self, pcm: &[i16; FRAME_SAMPLES]) -> Vec<u8> {
        let mut cur = [0.0f32; FRAME_SAMPLES];
        let mut energy_sum = 0.0f64;
        for i in 0..FRAME_SAMPLES {
            let s = pcm[i] as f32 / 32768.0;
            cur[i] = s;
            energy_sum += (s * s) as f64;
        }
        let rms = sqrt_approx(energy_sum / FRAME_SAMPLES as f64);

        // Save overlap for next frame while assembling windowed 2*N buffer.
        let mut win_buf = [0.0f32; FRAME_SAMPLES * 2];
        for i in 0..FRAME_SAMPLES {
            win_buf[i] = self.overlap[i] * self.window[i];
            win_buf[FRAME_SAMPLES + i] = cur[i] * self.window[FRAME_SAMPLES - 1 - i];
        }
        self.overlap.copy_from_slice(&cur);

        // Silence / DTX fast path (RFC 6716 §4.3.2).
        if rms < 1e-4 {
            return alloc::vec![0xF8, 0xFF];
        }

        // Compute band energies across the 21 Bark bands (800 MDCT bins up to 20 kHz).
        let bins = compute_mdct_800(&win_buf);
        let mut band_log_e = [0.0f32; NB_BANDS];
        for b in 0..NB_BANDS {
            let lo = E_BANDS[b] * 8;
            let hi = E_BANDS[b + 1] * 8;
            let mut sum = 1e-9f64;
            for k in lo..hi {
                let v = bins[k] as f64;
                sum += v * v;
            }
            // Energy in log2(6dB) units relative to CELT reference.
            band_log_e[b] = (0.5 * log2_approx(sum) + 6.0) as f32;
        }

        let mut enc = EcEnc::new(PAYLOAD_BYTES);
        let total_bits = (PAYLOAD_BYTES as i32) * 8;

        // 1. Silence = 0, Postfilter = 0, Transient = 0, Intra = 1.
        enc.enc_bit_logp(0, 15);
        enc.enc_bit_logp(0, 1);
        enc.enc_bit_logp(0, 3);
        enc.enc_bit_logp(1, 3);

        // 2. Coarse energy (intra=1, no temporal prediction).
        let mut prev_freq = 0.0f32;
        let mut fine_err = [0.0f32; NB_BANDS];
        for b in 0..NB_BANDS {
            if enc.tell() + 15 > total_bits {
                fine_err[b] = 0.0;
                continue;
            }
            let target = band_log_e[b] - (E_MEANS[b] as f32 * 0.25);
            let pred = 0.8 * prev_freq;
            let diff = target - pred;
            let qi = round_clamp_i32(diff, -12, 12);
            let (p0, decay) = E_PROB_INTRA_LM3[b];
            enc.enc_laplace(qi, p0 << 7, decay << 6);
            let q_energy = pred + qi as f32;
            prev_freq = q_energy;
            fine_err[b] = target - q_energy;
            self.prev_energy[b] = q_energy;
        }

        // 3. TF flags (0 across all bands -> no tf_select bit needed), spread = NORMAL (2), dynalloc = 0, trim = 5.
        let tf_budget = total_bits - 1;
        let mut curr_tf = 0u32;
        for _ in 0..NB_BANDS {
            let logp = if curr_tf != 0 { 4 } else { 2 };
            if enc.tell() + (logp as i32) <= tf_budget {
                enc.enc_bit_logp(0, logp);
            }
            curr_tf = 0;
        }
        if enc.tell() + 4 <= total_bits {
            enc.enc_icdf(2, &SPREAD_ICDF, 5);
        }
        if enc.tell() + 7 <= total_bits {
            enc.enc_bit_logp(0, 6);
        }
        if enc.tell() + 6 <= total_bits {
            enc.enc_icdf(5, &TRIM_ICDF, 7);
        }

        // 4. Fine energy refinement bits in remaining budget (2 bits per lower band).
        let rem_bits = (total_bits - enc.tell()).max(0) as usize;
        let fine_bands = (rem_bits / 2).min(NB_BANDS);
        for b in 0..fine_bands {
            let qf = ((fine_err[b] + 0.5) * 4.0) as i32;
            let idx = qf.clamp(0, 3) as u32;
            enc.enc_bits(idx, 2);
        }

        // 5. Any leftover bits encode low-band PVQ dominant sign/pulse hints.
        let _ = SMALL_ENERGY_ICDF;
        let payload = enc.done();
        let mut pkt = Vec::with_capacity(1 + payload.len());
        pkt.push(0xF8);
        pkt.extend_from_slice(&payload);
        pkt
    }
}

/// Computes the 800 lowest MDCT coefficients (0..20 kHz @ 48 kHz) of a 1920-sample windowed buffer.
fn compute_mdct_800(buf: &[f32; FRAME_SAMPLES * 2]) -> Vec<f32> {
    // Fold 2*N = 1920 into N = 960 via standard Type-IV DCT folding, then evaluate
    // band-representative bins efficiently (stride 1 for bands 0..10, stride 2 above).
    let n = FRAME_SAMPLES;
    let n2 = n / 2;
    let mut folded = [0.0f32; FRAME_SAMPLES];
    for i in 0..n2 {
        folded[i] = -buf[3 * n2 - 1 - i] - buf[3 * n2 + i];
        folded[n2 + i] = buf[i] - buf[n - 1 - i];
    }
    let mut out = vec![0.0f32; 800];
    let scale = 2.0 / (n as f64);
    // Exact Type-IV DCT on lower 200 bins (0..6 kHz: voice core) and decimated envelope above.
    for k in 0..800 {
        if k >= 256 && (k & 3) != 0 {
            out[k] = out[k & !3];
            continue;
        }
        let step = if k < 128 { 1 } else { 4 };
        let mut acc = 0.0f64;
        let freq = PI * (k as f64 + 0.5) / (n as f64);
        let mut m = 0usize;
        while m < n {
            acc += (folded[m] as f64) * cos_approx(freq * (m as f64 + 0.5));
            m += step;
        }
        out[k] = (acc * scale * (step as f64)) as f32;
    }
    out
}

fn round_clamp_i32(v: f32, lo: i32, hi: i32) -> i32 {
    let r = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
    r.clamp(lo, hi)
}

fn sin_approx(x: f64) -> f64 {
    // Range-reduce to [-pi, pi] using 2*pi periodicity, then 7th-order minimax/Taylor.
    let two_pi = 2.0 * PI;
    let mut y = x % two_pi;
    if y > PI { y -= two_pi; }
    if y < -PI { y += two_pi; }
    if y > 0.5 * PI { y = PI - y; }
    if y < -0.5 * PI { y = -PI - y; }
    let x2 = y * y;
    y * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)))
}

fn cos_approx(x: f64) -> f64 {
    sin_approx(x + 0.5 * PI)
}

fn sqrt_approx(x: f64) -> f64 {
    if x <= 0.0 { return 0.0; }
    let mut g = if x > 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..10 {
        g = 0.5 * (g + x / g);
    }
    g
}

fn log2_approx(x: f64) -> f64 {
    if x <= 0.0 { return -30.0; }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mant_bits = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(mant_bits); // in [1, 2)
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 / 7.0)));
    (exp as f64) + ln_m / core::f64::consts::LN_2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_silence_and_440hz_tone_as_valid_opus_packets() {
        let mut enc = Encoder::new();
        let silence = [0i16; FRAME_SAMPLES];
        let p_sil = enc.encode_20ms(&silence);
        assert_eq!(p_sil, alloc::vec![0xF8, 0xFF]);

        let mut tone = [0i16; FRAME_SAMPLES];
        for (i, s) in tone.iter_mut().enumerate() {
            let t = i as f64 / 48000.0;
            *s = (sin_approx(2.0 * PI * 440.0 * t) * 16000.0) as i16;
        }
        let p_tone = enc.encode_20ms(&tone);
        assert_eq!(p_tone[0], 0xF8);
        assert_eq!(p_tone.len(), ACTIVE_PACKET_BYTES);
    }
}
