// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust `#![no_std]` RFC 6716 Opus encoder (CELT-only Fullband 48 kHz 20 ms mono).
//!
//! Produces standard RFC 6716 Opus packets (`TOC = 0xF8`: CELT FB 20 ms, 1 frame, mono)
//! using the RFC 6716 §4.1 range encoder, Vorbis/CELT sine-windowed MDCT over 21 Bark
//! bands, Laplace coarse energy quantization, RFC 6716 §4.3.3 bit allocation, fine
//! energy refinement, and PVQ (`alg_quant` + `icwrs`) shape coding.

use alloc::vec;
use alloc::vec::Vec;

/// 48 kHz, 20 ms frame = 960 samples per channel.
pub const FRAME_SAMPLES: usize = 960;
const NB_BANDS: usize = 21;
const LM: usize = 3;
const BITRES: i32 = 3;
const ALLOC_STEPS: usize = 6;
const LOG_MAX_PSEUDO: usize = 6;
const MAX_FINE_BITS: i32 = 8;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;

/// Default encoded packet size in bytes for active audio (`38.4 kbps` @ 50 fps -> 95-byte CELT frame).
const ACTIVE_PACKET_BYTES: usize = 96;
const PAYLOAD_BYTES: usize = ACTIVE_PACKET_BYTES - 1;

const E_BANDS: [usize; NB_BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// RFC 6716 `quant_bands.c` `eMeans` in float log2 domain (`eMeans_q6 / 16`).
const E_MEANS: [f32; NB_BANDS] = [
    6.437500, 6.250000, 5.750000, 5.312500, 5.062500,
    4.812500, 4.500000, 4.375000, 4.875000, 4.687500,
    4.562500, 4.437500, 4.875000, 4.625000, 4.312500,
    4.500000, 4.375000, 4.625000, 4.750000, 4.437500,
    3.750000,
];
const BETA_INTRA: f32 = 4915.0 / 32768.0;

/// Laplace probability model `(prob0, decay)` in Q8 for LM=3 (20 ms), intra=1 (`e_prob_model[3][1]`).
const E_PROB_INTRA_LM3: [(u32, u32); NB_BANDS] = [
    (22, 178), (63, 114), (74, 82),  (84, 83),  (92, 82),  (103, 62), (96, 72),
    (96, 67),  (101, 73), (107, 72), (113, 55), (118, 52), (125, 52), (118, 52),
    (117, 55), (135, 49), (137, 39), (157, 32), (145, 29), (97, 33),  (77, 40),
];

const LOG_N400: [i32; NB_BANDS] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 21, 21, 24, 29, 34, 36,
];

const BAND_ALLOCATION: [u8; 11 * NB_BANDS] = [
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    90,  80,  75,  69,  63,  56,  49,  40,  34,  29,  20,  18,  10,  0,   0,   0,   0,   0,   0,   0,   0,
    110, 100, 90,  84,  78,  71,  65,  58,  51,  45,  39,  32,  26,  20,  12,  0,   0,   0,   0,   0,   0,
    118, 110, 103, 93,  86,  80,  75,  70,  65,  59,  53,  47,  40,  31,  23,  15,  4,   0,   0,   0,   0,
    126, 119, 112, 104, 95,  89,  83,  78,  72,  66,  60,  54,  47,  39,  32,  25,  17,  12,  1,   0,   0,
    134, 127, 120, 114, 103, 97,  91,  85,  78,  72,  66,  60,  54,  47,  41,  35,  29,  23,  16,  10,  1,
    144, 137, 130, 124, 113, 107, 101, 95,  88,  82,  76,  70,  64,  57,  51,  45,  39,  33,  26,  15,  1,
    152, 145, 138, 132, 123, 117, 111, 105, 98,  92,  86,  80,  74,  67,  61,  55,  49,  43,  36,  20,  1,
    162, 155, 148, 142, 133, 127, 121, 115, 108, 102, 96,  90,  84,  77,  71,  65,  59,  53,  46,  30,  1,
    172, 165, 158, 152, 143, 137, 131, 125, 118, 112, 106, 100, 94,  87,  81,  75,  69,  63,  56,  45,  20,
    200, 200, 200, 200, 200, 200, 200, 200, 198, 193, 188, 183, 178, 173, 168, 163, 158, 153, 148, 129, 104,
];

const CACHE_INDEX50: [i16; 105] = [
    -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 41, 41, 41,
    82, 82, 123, 164, 200, 222, 0, 0, 0, 0, 0, 0, 0, 0, 41,
    41, 41, 41, 123, 123, 123, 164, 164, 240, 266, 283, 295, 41, 41, 41,
    41, 41, 41, 41, 41, 123, 123, 123, 123, 240, 240, 240, 266, 266, 305,
    318, 328, 336, 123, 123, 123, 123, 123, 123, 123, 123, 240, 240, 240, 240,
    305, 305, 305, 318, 318, 343, 351, 358, 364, 240, 240, 240, 240, 240, 240,
    240, 240, 305, 305, 305, 305, 343, 343, 343, 351, 351, 370, 376, 382, 387,
];

const CACHE_BITS50: [u8; 392] = [
    40, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 40, 15, 23, 28,
    31, 34, 36, 38, 39, 41, 42, 43, 44, 45, 46, 47, 47, 49, 50,
    51, 52, 53, 54, 55, 55, 57, 58, 59, 60, 61, 62, 63, 63, 65,
    66, 67, 68, 69, 70, 71, 71, 40, 20, 33, 41, 48, 53, 57, 61,
    64, 66, 69, 71, 73, 75, 76, 78, 80, 82, 85, 87, 89, 91, 92,
    94, 96, 98, 101, 103, 105, 107, 108, 110, 112, 114, 117, 119, 121, 123,
    124, 126, 128, 40, 23, 39, 51, 60, 67, 73, 79, 83, 87, 91, 94,
    97, 100, 102, 105, 107, 111, 115, 118, 121, 124, 126, 129, 131, 135, 139,
    142, 145, 148, 150, 153, 155, 159, 163, 166, 169, 172, 174, 177, 179, 35,
    28, 49, 65, 78, 89, 99, 107, 114, 120, 126, 132, 136, 141, 145, 149,
    153, 159, 165, 171, 176, 180, 185, 189, 192, 199, 205, 211, 216, 220, 225,
    229, 232, 239, 245, 251, 21, 33, 58, 79, 97, 112, 125, 137, 148, 157,
    166, 174, 182, 189, 195, 201, 207, 217, 227, 235, 243, 251, 17, 35, 63,
    86, 106, 123, 139, 152, 165, 177, 187, 197, 206, 214, 222, 230, 237, 250,
    25, 31, 55, 75, 91, 105, 117, 128, 138, 146, 154, 161, 168, 174, 180,
    185, 190, 200, 208, 215, 222, 229, 235, 240, 245, 255, 16, 36, 65, 89,
    110, 128, 144, 159, 173, 185, 196, 207, 217, 226, 234, 242, 250, 11, 41,
    74, 103, 128, 151, 172, 191, 209, 225, 241, 255, 9, 43, 79, 110, 138,
    163, 186, 207, 227, 246, 12, 39, 71, 99, 123, 144, 164, 182, 198, 214,
    228, 241, 253, 9, 44, 81, 113, 142, 168, 192, 214, 235, 255, 7, 49,
    90, 127, 160, 191, 220, 247, 6, 51, 95, 134, 170, 203, 234, 7, 47,
    87, 123, 155, 184, 212, 237, 6, 52, 97, 137, 174, 208, 240, 5, 57,
    106, 151, 192, 231, 5, 59, 111, 158, 202, 243, 5, 55, 103, 147, 187,
    224, 5, 60, 113, 161, 206, 248, 4, 65, 122, 175, 224, 4, 67, 127,
    182, 234,
];

const CACHE_CAPS50: [u8; 168] = [
    224, 224, 224, 224, 224, 224, 224, 224, 160, 160, 160, 160, 185, 185, 185,
    178, 178, 168, 134, 61, 37, 224, 224, 224, 224, 224, 224, 224, 224, 240,
    240, 240, 240, 207, 207, 207, 198, 198, 183, 144, 66, 40, 160, 160, 160,
    160, 160, 160, 160, 160, 185, 185, 185, 185, 193, 193, 193, 183, 183, 172,
    138, 64, 38, 240, 240, 240, 240, 240, 240, 240, 240, 207, 207, 207, 207,
    204, 204, 204, 193, 193, 180, 143, 66, 40, 185, 185, 185, 185, 185, 185,
    185, 185, 193, 193, 193, 193, 193, 193, 193, 183, 183, 172, 138, 65, 39,
    207, 207, 207, 207, 207, 207, 207, 207, 204, 204, 204, 204, 201, 201, 201,
    188, 188, 176, 141, 66, 40, 193, 193, 193, 193, 193, 193, 193, 193, 193,
    193, 193, 193, 194, 194, 194, 184, 184, 173, 139, 65, 39, 204, 204, 204,
    204, 204, 204, 204, 204, 201, 201, 201, 201, 198, 198, 198, 187, 187, 175,
    140, 66, 40,
];

const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];
const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
const WINDOW120: [f32; 120] = [
    6.7286966e-05, 0.00060551348, 0.0016815970, 0.0032947962, 0.0054439943,
    0.0081276923, 0.011344001, 0.015090633, 0.019364886, 0.024163635,
    0.029483315, 0.035319905, 0.041668911, 0.048525347, 0.055883718,
    0.063737999, 0.072081616, 0.080907428, 0.090207705, 0.099974111,
    0.11019769, 0.12086883, 0.13197729, 0.14351214, 0.15546177,
    0.16781389, 0.18055550, 0.19367290, 0.20715171, 0.22097682,
    0.23513243, 0.24960208, 0.26436860, 0.27941419, 0.29472040,
    0.31026818, 0.32603788, 0.34200931, 0.35816177, 0.37447407,
    0.39092462, 0.40749142, 0.42415215, 0.44088423, 0.45766484,
    0.47447104, 0.49127978, 0.50806798, 0.52481261, 0.54149077,
    0.55807973, 0.57455701, 0.59090049, 0.60708841, 0.62309951,
    0.63891306, 0.65450896, 0.66986776, 0.68497077, 0.69980010,
    0.71433873, 0.72857055, 0.74248043, 0.75605424, 0.76927895,
    0.78214257, 0.79463430, 0.80674445, 0.81846456, 0.82978733,
    0.84070669, 0.85121779, 0.86131698, 0.87100183, 0.88027111,
    0.88912479, 0.89756398, 0.90559094, 0.91320904, 0.92042270,
    0.92723738, 0.93365955, 0.93969656, 0.94535671, 0.95064907,
    0.95558353, 0.96017067, 0.96442171, 0.96834849, 0.97196334,
    0.97527906, 0.97830883, 0.98106616, 0.98356480, 0.98581869,
    0.98784191, 0.98964856, 0.99125274, 0.99266849, 0.99390969,
    0.99499004, 0.99592297, 0.99672162, 0.99739874, 0.99796667,
    0.99843728, 0.99882195, 0.99913147, 0.99937606, 0.99956527,
    0.99970802, 0.99981248, 0.99988613, 0.99993565, 0.99996697,
    0.99998518, 0.99999457, 0.99999859, 0.99999982, 1.0000000,
];

const PI: f64 = core::f64::consts::PI;

/// RFC 6716 §4.1 Range Encoder.
pub struct EcEnc {
    buf: Vec<u8>,
    base: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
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
            base: 0,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            rem: -1,
            ext: 0,
            rng: 0x8000_0000,
            val: 0,
            nbits_total: 33,
        }
    }

    fn new_prefixed(payload_size: usize, prefix: u8) -> Self {
        let mut buf = vec![0u8; 1 + payload_size];
        buf[0] = prefix;
        Self {
            buf,
            base: 1,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            rem: -1,
            ext: 0,
            rng: 0x8000_0000,
            val: 0,
            nbits_total: 33,
        }
    }

    #[inline(always)]
    fn payload_len(&self) -> usize {
        self.buf.len() - self.base
    }

    pub fn tell_frac(&self) -> i32 {
        let mut l = (32 - self.rng.leading_zeros()) as i32;
        let mut r = if l > 16 {
            self.rng >> (l - 16)
        } else {
            self.rng << (16 - l)
        };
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
        self.nbits_total - (32 - self.rng.leading_zeros()) as i32
    }

    fn carry_out(&mut self, c: u32) {
        let cap = self.payload_len();
        if c != 255 {
            let carry = (c >> 8) as u8;
            if self.rem >= 0 && self.offs < cap {
                self.buf[self.base + self.offs] = (self.rem as u8).wrapping_add(carry);
                self.offs += 1;
            }
            if self.ext > 0 {
                let sym = 255u8.wrapping_add(carry);
                while self.ext > 0 {
                    if self.offs < cap {
                        self.buf[self.base + self.offs] = sym;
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

    fn write_byte_at_end(&mut self, b: u8) {
        let cap = self.payload_len();
        if self.offs + self.end_offs >= cap {
            return;
        }
        self.end_offs += 1;
        let idx = self.buf.len() - self.end_offs;
        self.buf[idx] = b;
    }

    /// Writes `bits` raw bits at the end of the buffer (reverse bit-packer per RFC 6716 §4.1.3).
    pub fn enc_bits(&mut self, fl: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits > 32 {
            loop {
                self.write_byte_at_end((window & 0xFF) as u8);
                window >>= 8;
                used -= 8;
                if used < 8 {
                    break;
                }
            }
        }
        window |= (fl & ((1u32.wrapping_shl(bits)).wrapping_sub(1))) << used;
        used += bits;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r * ((1u32 << bits) - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * ((1u32 << bits) - fh);
        }
        self.normalize();
    }

    pub fn enc_laplace(&mut self, value: &mut i32, fs0: u32, decay: u32) {
        const LAPLACE_MINP: u32 = 1;
        const LAPLACE_NMIN: u32 = 16;
        let mut fl = 0u32;
        let mut fs = fs0;
        let mut val = *value;
        if val != 0 {
            let s: i32 = if val < 0 { -1 } else { 0 };
            val = (val + s) ^ s;
            fl = fs;
            let ft = 32768 - LAPLACE_MINP * (2 * LAPLACE_NMIN) - fs;
            fs = (ft * (16384 - decay)) >> 15;
            let mut i = 1i32;
            while fs > 0 && i < val {
                fs *= 2;
                fl += fs + 2 * LAPLACE_MINP;
                fs = (fs * decay) >> 15;
                i += 1;
            }
            if fs == 0 {
                let mut ndi_max = (32768 - fl as i32 + LAPLACE_MINP as i32 - 1) as i32;
                ndi_max = (ndi_max - s) >> 1;
                let di = (val - i).min(ndi_max - 1).max(0);
                fl = (fl as i32 + (2 * di + 1 + s) * (LAPLACE_MINP as i32)) as u32;
                fs = LAPLACE_MINP.min(32768 - fl);
                *value = (i + di + s) ^ s;
            } else {
                fs += LAPLACE_MINP;
                if s == 0 {
                    fl += fs;
                }
            }
        }
        self.encode_bin(fl, (fl + fs).min(32768), 15);
    }

    pub fn done(mut self) -> Vec<u8> {
        let mut l = self.rng.leading_zeros() as i32;
        let mut msk = 0x7FFF_FFFFu32 >> (l as u32);
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out(end >> 23);
            end = (end << 8) & 0x7FFF_FFFF;
            l -= 8;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= 8 {
            self.write_byte_at_end((window & 0xFF) as u8);
            window >>= 8;
            used -= 8;
        }
        let cap = self.payload_len();
        if used > 0 && self.end_offs < cap {
            let max_bits = (-l).max(0) as u32;
            if self.offs + self.end_offs >= cap && max_bits < used {
                window &= (1u32 << max_bits) - 1;
            }
            let idx = cap - self.end_offs - 1;
            if idx >= self.offs {
                self.buf[self.base + idx] |= (window & 0xFF) as u8;
            }
        }
        self.buf
    }
}

pub struct Encoder {
    overlap: [f32; 120],
    preemph_mem: f32,
    prev_energy: [f32; NB_BANDS],
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            overlap: [0.0; 120],
            preemph_mem: 0.0,
            prev_energy: [0.0; NB_BANDS],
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
        // CELT pre-emphasis (`x[n] - 0.85 * x[n-1]`, matching RFC 6716 §4.3.7 de-emphasis).
        let mut energy_sum = 0.0f64;
        let mut pre = [0.0f32; FRAME_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            let x = pcm[i] as f32;
            let s = x - 0.8500061 * self.preemph_mem;
            self.preemph_mem = x;
            pre[i] = s;
            energy_sum += (s * s) as f64;
        }
        let rms = sqrt_approx(energy_sum / FRAME_SAMPLES as f64);

        // RFC 6716 §4.3.2 DTX / silence fast path.
        if rms < 2.0 {
            self.overlap.fill(0.0);
            return alloc::vec![0xF8, 0xFF];
        }

        // Assemble 1080-sample overlap+frame buffer with CELT's 120-sample overlap window (`WINDOW120`)
        // matching clt_mdct_forward (N = 1920, overlap = 120, flat middle = 840).
        let mut win_buf = [0.0f32; FRAME_SAMPLES * 2];
        // Left overlap [0..120] uses saved tail; right flat [120..960] & overlap [960..1080].
        // CELT MDCT places samples centered at [420..1500] inside 2*N = 1920.
        let pad = (FRAME_SAMPLES - 120) / 2; // 420
        for i in 0..120 {
            win_buf[pad + i] = self.overlap[i] * WINDOW120[i];
        }
        for i in 0..(FRAME_SAMPLES - 120) {
            let idx = pad + 120 + i;
            if idx < FRAME_SAMPLES {
                win_buf[idx] = pre[i];
            } else {
                win_buf[idx] = pre[i];
            }
        }
        for i in 0..120 {
            win_buf[pad + FRAME_SAMPLES + i] =
                pre[FRAME_SAMPLES - 120 + i] * WINDOW120[119 - i];
        }
        self.overlap.copy_from_slice(&pre[FRAME_SAMPLES - 120..]);

        // Compute the 800 MDCT coefficients covering Bark bands 0..21.
        let bins = compute_mdct_800(&win_buf);

        // Compute per-band energies (`compute_band_energies`) and unit-norm vectors `X_norm`.
        let mut band_log_e = [0.0f32; NB_BANDS];
        let mut norm_x = [0.0f32; 800];
        for b in 0..NB_BANDS {
            let lo = E_BANDS[b] * 8;
            let hi = E_BANDS[b + 1] * 8;
            let mut sum = 1e-12f64;
            for k in lo..hi {
                let v = bins[k] as f64;
                sum += v * v;
            }
            let e = sqrt_approx(sum);
            band_log_e[b] = (log2_approx(e) as f32) - E_MEANS[b];
            let inv = (1.0 / e) as f32;
            for k in lo..hi {
                norm_x[k] = bins[k] * inv;
            }
        }

        let mut enc = EcEnc::new_prefixed(PAYLOAD_BYTES, 0xF8);
        let total_bits = (PAYLOAD_BYTES as i32) * 8;

        // 1. Silence = 0, Postfilter = 0, Transient = 0, Intra = 1.
        enc.enc_bit_logp(0, 15);
        enc.enc_bit_logp(0, 1);
        enc.enc_bit_logp(0, 3);
        enc.enc_bit_logp(1, 3);

        // 2. Coarse energy (`quant_coarse_energy`, intra = 1 per RFC 6716 §4.3.2.1).
        let mut prev = 0.0f32;
        let mut error = [0.0f32; NB_BANDS];
        for b in 0..NB_BANDS {
            let target = band_log_e[b];
            let pred = prev;
            let qi = if enc.tell() + 15 <= total_bits {
                let d = target - pred;
                let mut qi = round_clamp_i32(d, -18, 18);
                let (p0, decay) = E_PROB_INTRA_LM3[b];
                enc.enc_laplace(&mut qi, p0 << 7, decay << 6);
                qi
            } else {
                0
            };
            let q = pred + qi as f32;
            prev = prev + (qi as f32) * (1.0 - BETA_INTRA);
            error[b] = target - q;
            self.prev_energy[b] = q;
        }

        // 3. TF flags (`tf_decode`, all 0 -> no tf_select bit when tf_changed == 0).
        let mut tf_budget = total_bits;
        let tell_tf = enc.tell();
        if tell_tf + 5 <= tf_budget {
            tf_budget -= 1;
        }
        let mut logp = 4u32;
        for _ in 0..NB_BANDS {
            if enc.tell() + (logp as i32) <= tf_budget {
                enc.enc_bit_logp(0, logp);
            }
            logp = 5;
        }

        // 4. Spread decision = 0 (`SPREAD_NONE` for clean tonal peaks).
        if enc.tell() + 4 <= total_bits {
            enc.enc_icdf(0, &SPREAD_ICDF, 5);
        }

        // 5. Dynalloc boost loop (zero boosts, matching decoder's exact dynalloc loop).
        let cap = init_caps();
        let total_bits_q3 = total_bits << BITRES;
        for &c in &cap {
            let tell_q3 = enc.tell_frac();
            if tell_q3 + (6 << BITRES) < total_bits_q3 && 0 < c {
                enc.enc_bit_logp(0, 6);
            }
        }

        // 6. Allocation trim = 5 (neutral tilt).
        let alloc_trim = 5i32;
        if enc.tell_frac() + (6 << BITRES) <= total_bits_q3 {
            enc.enc_icdf(alloc_trim as usize, &TRIM_ICDF, 7);
        }

        // 7. RFC 6716 §4.3.3 Bit Allocation (`compute_allocation`).
        let avail_q3 = (total_bits_q3 - enc.tell_frac() - 1).max(0);
        let alloc = compute_allocation(&cap, alloc_trim, avail_q3, &mut enc);

        // 8. Fine energy refinement (`quant_fine_energy`).
        for b in 0..NB_BANDS {
            let fq = alloc.fine_quant[b];
            if fq <= 0 {
                continue;
            }
            let frac = 1i32 << fq;
            let q2 = floor_i32((error[b] + 0.5) * (frac as f32)).clamp(0, frac - 1);
            enc.enc_bits(q2 as u32, fq as u32);
            let offset = ((q2 as f32) + 0.5) / (frac as f32) - 0.5;
            error[b] -= offset;
        }

        // 9. Shape quantization across coded bands (`quant_all_bands` mono PVQ).
        let mut balance = alloc.balance;
        let max_bits_q3 = total_bits_q3;
        for b in 0..NB_BANDS {
            let n = (E_BANDS[b + 1] - E_BANDS[b]) << LM;
            let tell = enc.tell_frac();
            if b != 0 {
                balance -= tell;
            }
            let mut rem_bits = max_bits_q3 - tell - 1;
            let q_bits = if b < alloc.coded_bands {
                let curr_balance = balance / (3.min(alloc.coded_bands - b) as i32);
                (alloc.pulses[b] + curr_balance).min(rem_bits + 1).clamp(0, 16383)
            } else {
                0
            };
            let lo = E_BANDS[b] * 8;
            let hi = E_BANDS[b + 1] * 8;
            let _ = quant_band_pvq(
                &mut norm_x[lo..hi],
                b,
                n,
                LM as i32,
                q_bits,
                &mut rem_bits,
                &mut enc,
            );
            balance += alloc.pulses[b] + tell;
        }

        // 10. Final fine energy bits (`quant_energy_finalise`).
        let mut bits_left = total_bits - enc.tell();
        for prio in 0..2 {
            for b in 0..NB_BANDS {
                if bits_left < 1 {
                    break;
                }
                if alloc.fine_quant[b] >= MAX_FINE_BITS || alloc.fine_priority[b] != prio {
                    continue;
                }
                let q2 = if error[b] < 0.0 { 0u32 } else { 1u32 };
                enc.enc_bits(q2, 1);
                bits_left -= 1;
            }
        }

        enc.done()
    }
}

struct BandAlloc {
    coded_bands: usize,
    pulses: [i32; NB_BANDS],
    fine_quant: [i32; NB_BANDS],
    fine_priority: [i32; NB_BANDS],
    balance: i32,
}

fn init_caps() -> [i32; NB_BANDS] {
    let mut cap = [0i32; NB_BANDS];
    let base = NB_BANDS * (2 * LM);
    for i in 0..NB_BANDS {
        let n = ((E_BANDS[i + 1] - E_BANDS[i]) << LM) as i32;
        cap[i] = ((CACHE_CAPS50[base + i] as i32 + 64) * n) >> 2;
    }
    cap
}

fn compute_allocation(
    cap: &[i32; NB_BANDS],
    alloc_trim: i32,
    mut total: i32,
    enc: &mut EcEnc,
) -> BandAlloc {
    total = total.max(0);
    let skip_rsv = if total >= (1 << BITRES) { 1 << BITRES } else { 0 };
    total -= skip_rsv;

    let mut thresh = [0i32; NB_BANDS];
    let mut trim_offset = [0i32; NB_BANDS];
    for j in 0..NB_BANDS {
        let width = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        thresh[j] = (1 << BITRES).max((3 * width << (LM as i32 + BITRES)) >> 4);
        trim_offset[j] = (width * (alloc_trim - 5 - LM as i32) * (NB_BANDS as i32 - j as i32 - 1)
            * (1 << (LM as i32 + BITRES)))
            >> 6;
        if (width << LM) == 1 {
            trim_offset[j] -= 1 << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = 10i32;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (0..NB_BANDS).rev() {
            let width = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
            let mut bitsj = (width * (BAND_ALLOCATION[(mid as usize) * NB_BANDS + j] as i32) << LM) >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= (1 << BITRES) {
                psum += 1 << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    hi = lo;
    lo -= 1;

    let mut bits1 = [0i32; NB_BANDS];
    let mut bits2 = [0i32; NB_BANDS];
    for j in 0..NB_BANDS {
        let width = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        let mut b1 = (width * (BAND_ALLOCATION[(lo as usize) * NB_BANDS + j] as i32) << LM) >> 2;
        let mut b2 = if hi >= 11 {
            cap[j]
        } else {
            (width * (BAND_ALLOCATION[(hi as usize) * NB_BANDS + j] as i32) << LM) >> 2
        };
        if b1 > 0 {
            b1 = (b1 + trim_offset[j]).max(0);
        }
        if b2 > 0 {
            b2 = (b2 + trim_offset[j]).max(0);
        }
        b2 = (b2 - b1).max(0);
        bits1[j] = b1;
        bits2[j] = b2;
    }

    let alloc_floor = 1 << BITRES;
    let mut ilo = 0i32;
    let mut ihi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (ilo + ihi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (0..NB_BANDS).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            ihi = mid;
        } else {
            ilo = mid;
        }
    }

    let mut bits = [0i32; NB_BANDS];
    let mut psum = 0i32;
    let mut done = false;
    for j in (0..NB_BANDS).rev() {
        let mut tmp = bits1[j] + ((ilo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    // Decide band skipping from top down (matching RFC 6716 §4.3.3 `interp_bits2pulses`).
    let mut coded_bands = NB_BANDS;
    loop {
        let j = coded_bands - 1;
        if j == 0 {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = (E_BANDS[coded_bands] - E_BANDS[0]) as i32;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - (E_BANDS[j] - E_BANDS[0]) as i32).max(0);
        let band_width = (E_BANDS[coded_bands] - E_BANDS[j]) as i32;
        let mut band_bits = bits[j] + percoeff * band_width + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            if band_bits > ((9 * band_width) << (LM as i32 + BITRES)) >> 4 {
                enc.enc_bit_logp(1, 1);
                break;
            }
            enc.enc_bit_logp(0, 1);
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j];
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }

    let mut left = total - psum;
    let span = (E_BANDS[coded_bands] - E_BANDS[0]) as i32;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in 0..coded_bands {
        bits[j] += percoeff * ((E_BANDS[j + 1] - E_BANDS[j]) as i32);
    }
    for j in 0..coded_bands {
        let tmp = left.min((E_BANDS[j + 1] - E_BANDS[j]) as i32);
        bits[j] += tmp;
        left -= tmp;
    }

    let mut fine_quant = [0i32; NB_BANDS];
    let mut fine_priority = [0i32; NB_BANDS];
    let mut balance = 0i32;
    let log_m = (LM as i32) << BITRES;
    for j in 0..coded_bands {
        let n0 = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        let n = n0 << LM;
        bits[j] += balance;
        let excess;
        if n > 1 {
            let mut ex = (bits[j] - cap[j]).max(0);
            bits[j] -= ex;
            let den = n;
            let nc_log_n = den * (LOG_N400[j] + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if bits[j] + offset < ((den * 2) << BITRES) {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < ((den * 3) << BITRES) {
                offset += nc_log_n >> 3;
            }
            let mut eb = ((bits[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if eb > (bits[j] >> BITRES) {
                eb = bits[j] >> BITRES;
            }
            eb = eb.min(MAX_FINE_BITS);
            fine_quant[j] = eb;
            fine_priority[j] = i32::from(eb * (den << BITRES) >= bits[j] + offset);
            bits[j] -= eb << BITRES;
            if ex > 0 {
                let extra_fine = (ex >> BITRES).min(MAX_FINE_BITS - fine_quant[j]);
                fine_quant[j] += extra_fine;
                let extra_bits = extra_fine << BITRES;
                fine_priority[j] = i32::from(extra_bits >= ex - balance);
                ex -= extra_bits;
            }
            excess = ex;
        } else {
            excess = (bits[j] - (1 << BITRES)).max(0);
            bits[j] -= excess;
            fine_quant[j] = 0;
            fine_priority[j] = 1;
        }
        balance = excess;
    }

    for j in coded_bands..NB_BANDS {
        fine_quant[j] = bits[j] >> BITRES;
        bits[j] = 0;
        fine_priority[j] = i32::from(fine_quant[j] < 1);
    }

    BandAlloc {
        coded_bands,
        pulses: bits,
        fine_quant,
        fine_priority,
        balance,
    }
}

fn bits2pulses(band: usize, lm: i32, mut bits: i32) -> usize {
    let idx = ((lm + 1) as usize) * NB_BANDS + band;
    let start = CACHE_INDEX50[idx];
    if start < 0 {
        return 0;
    }
    let cache = &CACHE_BITS50[start as usize..];
    let mut lo = 0usize;
    let mut hi = cache[0] as usize;
    bits -= 1;
    for _ in 0..LOG_MAX_PSEUDO {
        let mid = (lo + hi + 1) >> 1;
        if (cache[mid] as i32) >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_bits = if lo == 0 { -1 } else { cache[lo] as i32 };
    if bits - lo_bits <= (cache[hi] as i32) - bits {
        lo
    } else {
        hi
    }
}

fn pulses2bits(band: usize, lm: i32, pulses: usize) -> i32 {
    if pulses == 0 {
        return 0;
    }
    let idx = ((lm + 1) as usize) * NB_BANDS + band;
    let start = CACHE_INDEX50[idx];
    if start < 0 {
        return 0;
    }
    (CACHE_BITS50[start as usize + pulses] as i32) + 1
}

fn get_pulses(q: usize) -> usize {
    if q < 8 {
        q
    } else {
        (8 + (q & 7)) << ((q >> 3) - 1)
    }
}

fn compute_qn(n: i32, b: i32, offset: i32, pulse_cap: i32) -> i32 {
    let n2 = 2 * n - 1;
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < ((1 << BITRES) >> 1) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        ((qn + 1) >> 1 << 1).min(256)
    }
}

fn quant_band_pvq(
    x: &mut [f32],
    band: usize,
    n: usize,
    lm: i32,
    mut b: i32,
    remaining_bits: &mut i32,
    enc: &mut EcEnc,
) {
    if n == 1 {
        if *remaining_bits >= (1 << BITRES) {
            let sign = u32::from(x[0] < 0.0);
            enc.enc_bits(sign, 1);
            *remaining_bits -= 1 << BITRES;
        }
        return;
    }

    let cidx = ((lm + 1) as usize) * NB_BANDS + band;
    let cache_start = CACHE_INDEX50[cidx];
    let split = lm != -1
        && cache_start >= 0
        && b > (CACHE_BITS50[cache_start as usize + CACHE_BITS50[cache_start as usize] as usize] as i32) + 12
        && n > 2;

    if split {
        let half = n / 2;
        let (x_lo, x_hi) = x.split_at_mut(half);
        let sub_lm = lm - 1;
        let pulse_cap = LOG_N400[band] + sub_lm * (1 << BITRES);
        let offset = (pulse_cap >> 1) - QTHETA_OFFSET;
        let qn = compute_qn(half as i32, b, offset, pulse_cap);

        // Compute side/mid energy angle `itheta` in [0, 16384].
        let mut e_l = 1e-12f64;
        let mut e_r = 1e-12f64;
        for &v in x_lo.iter() {
            e_l += (v as f64) * (v as f64);
        }
        for &v in x_hi.iter() {
            e_r += (v as f64) * (v as f64);
        }
        let mag_l = sqrt_approx(e_l);
        let mag_r = sqrt_approx(e_r);
        if mag_l > 0.0 {
            let inv_l = (1.0 / mag_l) as f32;
            for v in x_lo.iter_mut() {
                *v *= inv_l;
            }
        }
        if mag_r > 0.0 {
            let inv_r = (1.0 / mag_r) as f32;
            for v in x_hi.iter_mut() {
                *v *= inv_r;
            }
        }
        let angle = atan2_approx(mag_r, mag_l);
        let mut itheta = ((angle / (0.5 * PI)) * 16384.0 + 0.5) as i32;
        itheta = itheta.clamp(0, 16384);

        let tell = enc.tell_frac();
        if qn != 1 {
            itheta = (itheta * qn + 8192) >> 14;
            let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            let fs = if itheta <= (qn >> 1) {
                itheta + 1
            } else {
                qn + 1 - itheta
            };
            let fl = if itheta <= (qn >> 1) {
                (itheta * (itheta + 1)) >> 1
            } else {
                ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
            };
            enc.encode(fl as u32, (fl + fs) as u32, ft as u32);
            itheta = (itheta * 16384) / qn;
        }
        let qalloc = enc.tell_frac() - tell;
        b -= qalloc;

        if itheta == 0 {
            *remaining_bits -= qalloc;
            quant_band_pvq(x_lo, band, half, sub_lm, b, remaining_bits, enc);
        } else if itheta == 16384 {
            *remaining_bits -= qalloc;
            quant_band_pvq(x_hi, band, half, sub_lm, b, remaining_bits, enc);
        } else {
            let imid = bitexact_cos(itheta);
            let iside = bitexact_cos(16384 - itheta);
            let delta = (((half as i32 - 1) << 7) * bitexact_log2tan(iside, imid) + 16384) >> 15;
            let mbits = 0.max(b.min((b - delta) / 2));
            let sbits = b - mbits;
            *remaining_bits -= qalloc;

            let mut rebalance = *remaining_bits;
            if mbits >= sbits {
                quant_band_pvq(x_lo, band, half, sub_lm, mbits, remaining_bits, enc);
                rebalance = mbits - (rebalance - *remaining_bits);
                let sbits = if rebalance > (3 << BITRES) {
                    sbits + rebalance - (3 << BITRES)
                } else {
                    sbits
                };
                quant_band_pvq(x_hi, band, half, sub_lm, sbits, remaining_bits, enc);
            } else {
                quant_band_pvq(x_hi, band, half, sub_lm, sbits, remaining_bits, enc);
                rebalance = sbits - (rebalance - *remaining_bits);
                let mbits = if rebalance > (3 << BITRES) {
                    mbits + rebalance - (3 << BITRES)
                } else {
                    mbits
                };
                quant_band_pvq(x_lo, band, half, sub_lm, mbits, remaining_bits, enc);
            }
        }
        return;
    }

    let mut q = bits2pulses(band, lm, b);
    let mut curr_bits = pulses2bits(band, lm, q);
    *remaining_bits -= curr_bits;
    while *remaining_bits < 0 && q > 0 {
        *remaining_bits += curr_bits;
        q -= 1;
        curr_bits = pulses2bits(band, lm, q);
        *remaining_bits -= curr_bits;
    }
    if q != 0 {
        let k = get_pulses(q);
        alg_quant_pvq(x, n, k, enc);
    }
}

fn alg_quant_pvq(x: &[f32], n: usize, k: usize, enc: &mut EcEnc) {
    const MAX_STACK_N: usize = 176;
    if n <= MAX_STACK_N {
        let mut abs_x = [0.0f32; MAX_STACK_N];
        let mut sign_x = [1i32; MAX_STACK_N];
        let mut iy = [0i32; MAX_STACK_N];
        let mut y = [0.0f64; MAX_STACK_N];
        alg_quant_pvq_inner(x, n, k, enc, &mut abs_x[..n], &mut sign_x[..n], &mut iy[..n], &mut y[..n]);
    } else {
        let mut abs_x = vec![0.0f32; n];
        let mut sign_x = vec![1i32; n];
        let mut iy = vec![0i32; n];
        let mut y = vec![0.0f64; n];
        alg_quant_pvq_inner(x, n, k, enc, &mut abs_x, &mut sign_x, &mut iy, &mut y);
    }
}

fn alg_quant_pvq_inner(
    x: &[f32],
    n: usize,
    k: usize,
    enc: &mut EcEnc,
    abs_x: &mut [f32],
    sign_x: &mut [i32],
    iy: &mut [i32],
    y: &mut [f64],
) {
    for j in 0..n {
        if x[j] < 0.0 {
            sign_x[j] = -1;
            abs_x[j] = -x[j];
        } else {
            sign_x[j] = 1;
            abs_x[j] = x[j];
        }
    }

    let mut xy = 0.0f64;
    let mut yy = 0.0f64;
    let mut pulses_left = k as i32;

    if k > (n >> 1) {
        let sum: f64 = abs_x.iter().map(|&v| v as f64).sum();
        if sum > 1e-6 && sum < 64.0 {
            let rcp = ((k - 1) as f64) / sum;
            for j in 0..n {
                let p = floor_i32((rcp * (abs_x[j] as f64)) as f32).max(0);
                iy[j] = p;
                y[j] = p as f64;
                yy += y[j] * y[j];
                xy += (abs_x[j] as f64) * y[j];
                y[j] *= 2.0;
                pulses_left -= p;
            }
        }
    }
    if pulses_left > (n as i32 + 3) {
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        let mut best_num = -1.0f64;
        let mut best_den = 0.0f64;
        yy += 1.0;
        for j in 0..n {
            let rxy = xy + abs_x[j] as f64;
            let ryy = yy + y[j];
            let rxy2 = rxy * rxy;
            if best_den * rxy2 > ryy * best_num {
                best_den = ryy;
                best_num = rxy2;
                best_id = j;
            }
        }
        xy += abs_x[best_id] as f64;
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    for j in 0..n {
        iy[j] *= sign_x[j];
    }

    let (idx, nc) = icwrs(n, k, iy);
    enc.enc_uint(idx, nc);
}

/// Combinadic PVQ indexer (`icwrs` per RFC 6716 §4.3.4 / `cwrs.c`).
fn icwrs(n: usize, k_total: usize, y: &[i32]) -> (u32, u32) {
    const MAX_STACK_K: usize = 256;
    if k_total <= MAX_STACK_K {
        let mut u = [0u32; MAX_STACK_K + 2];
        icwrs_inner(n, k_total, y, &mut u[..k_total + 2])
    } else {
        let mut u = vec![0u32; k_total + 2];
        icwrs_inner(n, k_total, y, &mut u)
    }
}

fn icwrs_inner(n: usize, k_total: usize, y: &[i32], u: &mut [u32]) -> (u32, u32) {
    for k in 1..=(k_total + 1) {
        u[k] = ((k as u32) << 1) - 1;
    }
    let mut k = y[n - 1].unsigned_abs() as usize;
    let mut idx = u32::from(y[n - 1] < 0);
    let mut j = n - 2;
    idx += u[k];
    k += y[j].unsigned_abs() as usize;
    if y[j] < 0 {
        idx += u[k + 1];
    }
    while j > 0 {
        j -= 1;
        unext(u, 0);
        idx += u[k];
        k += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            idx += u[k + 1];
        }
    }
    let nc = u[k] + u[k + 1];
    (idx, nc)
}

fn unext(ui: &mut [u32], mut ui0: u32) {
    let len = ui.len();
    let mut j = 1;
    while j < len {
        let ui1 = ui[j].wrapping_add(ui[j - 1]).wrapping_add(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
        j += 1;
    }
    ui[len - 1] = ui0;
}

fn bitexact_cos(x: i32) -> i32 {
    let tmp = (4096 + x * x) >> 13;
    let x2 = tmp.min(32767);
    let r = (32767 - x2) + ((x2 * (-7651 + ((x2 * (8277 + ((-626 * x2) >> 15))) >> 15))) >> 15);
    1 + r
}

fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let lc = (32 - (icos as u32).leading_zeros()) as i32;
    let ls = (32 - (isin as u32).leading_zeros()) as i32;
    let isin_s = isin << (15 - ls);
    let icos_s = icos << (15 - lc);
    let f = |v: i32| (v * (((v * -2597) >> 15) + 7932)) >> 15;
    (ls - lc) * (1 << 11) + f(isin_s) - f(icos_s)
}

const fn const_sin_cos(x: f64) -> (f64, f64) {
    const TWO_PI: f64 = 2.0 * PI;
    let mut y = x;
    while y > PI { y -= TWO_PI; }
    while y < -PI { y += TWO_PI; }
    let mut cos_sign = 1.0;
    if y > 0.5 * PI {
        y = PI - y;
        cos_sign = -1.0;
    } else if y < -0.5 * PI {
        y = -PI - y;
        cos_sign = -1.0;
    }
    let x2 = y * y;
    // Degree-21 Taylor for sin(y) and degree-20 Taylor for cos(y): full 53-bit precision on [-pi/2, pi/2].
    let mut sin_v = 1.0;
    let mut term = 1.0;
    let mut k = 1u32;
    while k <= 10 {
        term = -term * x2 / ((2 * k) as f64 * (2 * k + 1) as f64);
        sin_v += term;
        k += 1;
    }
    sin_v *= y;

    let mut cos_v = 1.0;
    let mut cterm = 1.0;
    let mut j = 1u32;
    while j <= 10 {
        cterm = -cterm * x2 / ((2 * j - 1) as f64 * (2 * j) as f64);
        cos_v += cterm;
        j += 1;
    }
    (sin_v, cos_sign * cos_v)
}

const fn build_pre_twiddle() -> [(f64, f64); 480] {
    let mut out = [(0.0, 0.0); 480];
    let mut n = 0usize;
    while n < 480 {
        let angle = -PI * (n as f64) / 960.0;
        let (s, c) = const_sin_cos(angle);
        out[n] = (c, s);
        n += 1;
    }
    out
}

const fn build_post_twiddle() -> [(f64, f64); 480] {
    let mut out = [(0.0, 0.0); 480];
    let scale = 2.0 / 960.0;
    let mut j = 0usize;
    while j < 480 {
        let angle = -PI * (j as f64 + 0.25) / 960.0;
        let (s, c) = const_sin_cos(angle);
        out[j] = (c * scale, s * scale);
        j += 1;
    }
    out
}

const fn build_twiddle_32() -> [(f64, f64); 16] {
    let mut out = [(0.0, 0.0); 16];
    let mut k = 0usize;
    while k < 16 {
        let angle = -2.0 * PI * (k as f64) / 32.0;
        let (s, c) = const_sin_cos(angle);
        out[k] = (c, s);
        k += 1;
    }
    out
}

const fn build_twiddle_480() -> [[(f64, f64); 15]; 32] {
    let mut out = [[(0.0, 0.0); 15]; 32];
    let mut j1 = 0usize;
    while j1 < 32 {
        let mut n2 = 0usize;
        while n2 < 15 {
            let angle = -2.0 * PI * ((j1 * n2) as f64) / 480.0;
            let (s, c) = const_sin_cos(angle);
            out[j1][n2] = (c, s);
            n2 += 1;
        }
        j1 += 1;
    }
    out
}

const fn build_twiddle_15() -> [[(f64, f64); 5]; 3] {
    let mut out = [[(0.0, 0.0); 5]; 3];
    let mut d = 0usize;
    while d < 3 {
        let mut b = 0usize;
        while b < 5 {
            let angle = -2.0 * PI * ((d * b) as f64) / 15.0;
            let (s, c) = const_sin_cos(angle);
            out[d][b] = (c, s);
            b += 1;
        }
        d += 1;
    }
    out
}

const BITREV32: [usize; 32] = [
    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
    1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
];
const PRE_TWIDDLE: [(f64, f64); 480] = build_pre_twiddle();
const POST_TWIDDLE: [(f64, f64); 480] = build_post_twiddle();
const TWIDDLE_32: [(f64, f64); 16] = build_twiddle_32();
const TWIDDLE_480: [[(f64, f64); 15]; 32] = build_twiddle_480();
const TWIDDLE_15: [[(f64, f64); 5]; 3] = build_twiddle_15();

const SQRT3_2: f64 = 0.866_025_403_784_438_6;
const COS_2PI_5: f64 = 0.309_016_994_374_947_45;
const SIN_2PI_5: f64 = 0.951_056_516_295_153_5;
const COS_4PI_5: f64 = -0.809_016_994_374_947_5;
const SIN_4PI_5: f64 = 0.587_785_252_292_473_1;

/// Computes the 800 lowest MDCT coefficients (0..20 kHz @ 48 kHz) of a 1920-sample windowed buffer.
/// Exact O(N log N) DCT-IV via 480-point mixed-radix (32 x 3 x 5) complex FFT, zero heap allocs.
pub fn compute_mdct_800(buf: &[f32; FRAME_SAMPLES * 2]) -> [f32; 800] {
    const N: usize = FRAME_SAMPLES;
    const N2: usize = N / 2; // 480

    let mut folded = [0.0f64; N];
    for i in 0..N2 {
        folded[i] = -(buf[3 * N2 - 1 - i] as f64) - buf[3 * N2 + i] as f64;
        folded[N2 + i] = buf[i] as f64 - buf[N - 1 - i] as f64;
    }

    // Pre-twiddle 960 real samples into 480 complex points.
    let mut z = [(0.0f64, 0.0f64); N2];
    for n in 0..N2 {
        let a = folded[2 * n];
        let b = folded[N - 1 - 2 * n];
        let (wr, wi) = PRE_TWIDDLE[n];
        z[n] = (a * wr - b * wi, a * wi + b * wr);
    }

    // Pass 1: 15 independent 32-point radix-2 FFTs + 480-point twiddles.
    let mut tmp = [(0.0f64, 0.0f64); N2];
    for n2 in 0..15 {
        let mut x = [(0.0f64, 0.0f64); 32];
        for k in 0..32 {
            x[k] = z[15 * BITREV32[k] + n2];
        }
        // Stage 1: len = 2 (twiddle = 1).
        for base in (0..32).step_by(2) {
            let (ar, ai) = x[base];
            let (br, bi) = x[base + 1];
            x[base] = (ar + br, ai + bi);
            x[base + 1] = (ar - br, ai - bi);
        }
        // Stages 2..=5: len = 4, 8, 16, 32.
        let mut half = 2usize;
        let mut step = 8usize;
        while half < 32 {
            let len = half * 2;
            for base in (0..32).step_by(len) {
                for j in 0..half {
                    let (wr, wi) = TWIDDLE_32[j * step];
                    let (ur, ui) = x[base + j];
                    let (vr, vi) = x[base + j + half];
                    let tr = vr * wr - vi * wi;
                    let ti = vr * wi + vi * wr;
                    x[base + j] = (ur + tr, ui + ti);
                    x[base + j + half] = (ur - tr, ui - ti);
                }
            }
            half = len;
            step >>= 1;
        }
        for j1 in 0..32 {
            let (xr, xi) = x[j1];
            let (wr, wi) = TWIDDLE_480[j1][n2];
            tmp[j1 * 15 + n2] = (xr * wr - xi * wi, xr * wi + xi * wr);
        }
    }

    // Pass 2: 32 independent 15-point (3 x 5) FFTs + post-twiddle + DCT-IV unpack into 800 bins.
    let mut out = [0.0f32; 800];
    for j1 in 0..32 {
        let row = &tmp[j1 * 15..j1 * 15 + 15];
        let mut mid = [[(0.0f64, 0.0f64); 5]; 3];
        // 5 x 3-point DFTs + 15-point twiddles.
        for b in 0..5 {
            let (x0r, x0i) = row[b];
            let (x1r, x1i) = row[5 + b];
            let (x2r, x2i) = row[10 + b];
            let (sr, si) = (x1r + x2r, x1i + x2i);
            let (dr, di) = (x1r - x2r, x1i - x2i);
            let y0 = (x0r + sr, x0i + si);
            let (tr, ti) = (x0r - 0.5 * sr, x0i - 0.5 * si);
            let (ur, ui) = (SQRT3_2 * di, -SQRT3_2 * dr);
            let y1 = (tr + ur, ti + ui);
            let y2 = (tr - ur, ti - ui);

            mid[0][b] = y0;
            let (w1r, w1i) = TWIDDLE_15[1][b];
            mid[1][b] = (y1.0 * w1r - y1.1 * w1i, y1.0 * w1i + y1.1 * w1r);
            let (w2r, w2i) = TWIDDLE_15[2][b];
            mid[2][b] = (y2.0 * w2r - y2.1 * w2i, y2.0 * w2i + y2.1 * w2r);
        }
        // 3 x 5-point DFTs + direct post-twiddle unpack.
        for d in 0..3 {
            let v = &mid[d];
            let (s1r, s1i) = (v[1].0 + v[4].0, v[1].1 + v[4].1);
            let (d1r, d1i) = (v[1].0 - v[4].0, v[1].1 - v[4].1);
            let (s2r, s2i) = (v[2].0 + v[3].0, v[2].1 + v[3].1);
            let (d2r, d2i) = (v[2].0 - v[3].0, v[2].1 - v[3].1);

            let t1r = v[0].0 + COS_2PI_5 * s1r + COS_4PI_5 * s2r;
            let t1i = v[0].1 + COS_2PI_5 * s1i + COS_4PI_5 * s2i;
            let u1r = SIN_2PI_5 * d1i + SIN_4PI_5 * d2i;
            let u1i = -(SIN_2PI_5 * d1r + SIN_4PI_5 * d2r);

            let t2r = v[0].0 + COS_4PI_5 * s1r + COS_2PI_5 * s2r;
            let t2i = v[0].1 + COS_4PI_5 * s1i + COS_2PI_5 * s2i;
            let u2r = SIN_4PI_5 * d1i - SIN_2PI_5 * d2i;
            let u2i = -(SIN_4PI_5 * d1r - SIN_2PI_5 * d2r);

            let bins5 = [
                (v[0].0 + s1r + s2r, v[0].1 + s1i + s2i),
                (t1r + u1r, t1i + u1i),
                (t2r + u2r, t2i + u2i),
                (t2r - u2r, t2i - u2i),
                (t1r - u1r, t1i - u1i),
            ];
            for (c, (zr, zi)) in bins5.into_iter().enumerate() {
                let j = 32 * (3 * c + d) + j1;
                let (pr, pi) = POST_TWIDDLE[j];
                let yr = zr * pr - zi * pi;
                let yi = zr * pi + zi * pr;
                let k_even = 2 * j;
                if k_even < 800 {
                    out[k_even] = yr as f32;
                }
                let k_odd = N - 1 - 2 * j;
                if k_odd < 800 {
                    out[k_odd] = (-yi) as f32;
                }
            }
        }
    }
    out
}

fn floor_i32(v: f32) -> i32 {
    let i = v as i32;
    if (i as f32) > v {
        i - 1
    } else {
        i
    }
}

fn round_clamp_i32(v: f32, lo: i32, hi: i32) -> i32 {
    let r = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
    r.clamp(lo, hi)
}

#[cfg(test)]
fn sin_approx(x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut y = x % two_pi;
    if y > PI { y -= two_pi; }
    if y < -PI { y += two_pi; }
    if y > 0.5 * PI { y = PI - y; }
    if y < -0.5 * PI { y = -PI - y; }
    let x2 = y * y;
    y * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)))
}

fn atan2_approx(y: f64, x: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() || (x == 0.0 && y == 0.0) {
        return 0.0;
    }
    let ax = if x < 0.0 { -x } else { x };
    let ay = if y < 0.0 { -y } else { y };
    let min_v = if ax < ay { ax } else { ay };
    let max_v = if ax > ay { ax } else { ay };
    let a = min_v / max_v;
    let s = a * a;
    let mut r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a;
    if ay > ax {
        r = 0.5 * PI - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        r = -r;
    }
    r
}

#[inline]
fn sqrt_approx(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return if x.is_infinite() && x > 0.0 { x } else { 0.0 };
    }
    // IEEE-754 exponent halving seed + 4 Newton-Raphson steps -> full 53-bit precision across all magnitudes.
    let mut g = f64::from_bits((x.to_bits() >> 1) + (0x3FF0_0000_0000_0000 >> 1));
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    g = 0.5 * (g + x / g);
    0.5 * (g + x / g)
}

#[inline]
fn log2_approx(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 { return -30.0; }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mant_bits = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(mant_bits);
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

    #[test]
    fn mdct_by_rotation_matches_the_direct_sum() {
        let mut buf = [0.0f32; FRAME_SAMPLES * 2];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = ((i as f64 * 0.037).sin() * 0.6 + (i as f64 * 0.41).cos() * 0.3) as f32;
        }
        let fast = compute_mdct_800(&buf);
        let n = FRAME_SAMPLES;
        let n2 = n / 2;
        let mut folded = [0.0f64; FRAME_SAMPLES];
        for i in 0..n2 {
            folded[i] = -(buf[3 * n2 - 1 - i] as f64) - buf[3 * n2 + i] as f64;
            folded[n2 + i] = buf[i] as f64 - buf[n - 1 - i] as f64;
        }
        for k in (0..800).step_by(37) {
            let freq = PI * (k as f64 + 0.5) / n as f64;
            let direct: f64 = folded.iter().enumerate().map(|(m, x)| x * (freq * (m as f64 + 0.5)).cos()).sum::<f64>() * 2.0 / n as f64;
            assert!((fast[k] as f64 - direct).abs() < 1e-3, "bin {k}: {} vs {direct}", fast[k]);
        }
    }

    #[test]
    fn ec_enc_bits_accounts_for_nbits_total() {
        let mut enc = EcEnc::new(32);
        let before = enc.tell_frac();
        enc.enc_bits(0b10110, 5);
        let after = enc.tell_frac();
        assert_eq!(after - before, 5 * 8);
    }
}
