// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What packed and compressed texels hold, worked out on the CPU: the reference the
//! texture unit is checked against. From the Khronos Data Format Specification (BC1 to
//! BC7) and Vulkan's packed formats. Of BC6H only the one-region mode with 10-bit ends
//! and of BC7 only mode 6 are decoded.

use crate::image::{Num, Pack};

const OF_64: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

const UNORM4: [f32; 16] = make_unorm(15.0);
const UNORM5: [f32; 32] = make_unorm(31.0);
const UNORM6: [f32; 64] = make_unorm(63.0);
const UNORM8: [f32; 256] = make_unorm(255.0);
const SNORM8: [f32; 256] = make_snorm8();

const fn make_unorm<const N: usize>(denom: f32) -> [f32; N] {
    let mut t = [0.0; N];
    let mut i = 0;
    while i < N {
        t[i] = i as f32 / denom;
        i += 1;
    }
    t
}

const fn make_snorm8() -> [f32; 256] {
    let mut t = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        let s = i as u8 as i8;
        let clamped = if s < -127 { -127 } else { s };
        t[i] = clamped as f32 / 127.0;
        i += 1;
    }
    t
}

#[inline(always)]
fn load_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().expect("8-byte block half"))
}

/// Branchless IEEE-754 binary16 -> binary32 conversion, bit-identical to
/// `sex_bobbin::tensor::f16_to_f32` for all 65,536 `u16` values.
#[inline(always)]
fn f16_to_f32_fast(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        // Exact for zero and all 10-bit subnormals: 2^-24 (0x3380_0000) is normal in f32.
        sign | (frac as f32 * f32::from_bits(0x3380_0000)).to_bits()
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Binary16 -> binary32 for guaranteed-finite values (`exp < 31`, as produced by BC6H mode 3).
#[inline(always)]
fn f16_finite_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp != 0 {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    } else {
        sign | (frac as f32 * f32::from_bits(0x3380_0000)).to_bits()
    };
    f32::from_bits(bits)
}

/// A float with 5 bits of exponent, `m` of mantissa and no sign.
#[inline(always)]
fn small_float(v: u32, m: u32) -> f32 {
    f16_to_f32_fast((v << (10 - m)) as u16)
}

/// One 32-bit packed texel; `None` for a format of another kind. Alpha is 1 where there
/// is none, and integers come as their bits.
pub fn packed(pack: Pack, num: Num, v: u32) -> Option<[f32; 4]> {
    Some(match pack {
        Pack::Rgb10a2 => {
            let c = [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023, v >> 30];
            match num {
                Num::Unorm => [c[0] as f32 / 1023.0, c[1] as f32 / 1023.0, c[2] as f32 / 1023.0, c[3] as f32 / 3.0],
                _ => c.map(f32::from_bits),
            }
        }
        Pack::Rg11b10 => [small_float(v & 2047, 6), small_float((v >> 11) & 2047, 6), small_float(v >> 22, 5), 1.0],
        Pack::Rgb9e5 => {
            // 2^(e - 15 - 9), as a float's own exponent.
            let scale = f32::from_bits((v >> 27) + 127 - 24 << 23);
            let c = |s: u32| ((v >> s) & 511) as f32 * scale;
            [c(0), c(9), c(18), 1.0]
        }
        _ => return None,
    })
}

/// The sixteen texels of a compressed block, row by row, before any sRGB decoding.
/// `None` for a format that is not compressed, or a mode not decoded here.
pub fn block(pack: Pack, num: Num, b: &[u8]) -> Option<[[f32; 4]; 16]> {
    let mut out = [[0.0, 0.0, 0.0, 1.0]; 16];
    match pack {
        Pack::Bc1 => colours(load_u64(b), true, &mut out),
        Pack::Bc2 => {
            let alpha = load_u64(b);
            colours(load_u64(&b[8..]), false, &mut out);
            let mut a = alpha;
            for t in &mut out {
                t[3] = UNORM4[(a & 0xf) as usize];
                a >>= 4;
            }
        }
        Pack::Bc3 => {
            let alpha = load_u64(b);
            colours(load_u64(&b[8..]), false, &mut out);
            channel(alpha, Num::Unorm, 3, &mut out);
        }
        Pack::Bc4 => channel(load_u64(b), num, 0, &mut out),
        Pack::Bc5 => {
            let lo = load_u64(b);
            let hi = load_u64(&b[8..]);
            channel(lo, num, 0, &mut out);
            channel(hi, num, 1, &mut out);
        }
        Pack::Bc6 { signed } => return half_floats(b, signed),
        Pack::Bc7 => return bc7_mode6(b),
        _ => return None,
    }
    Some(out)
}

/// BC1's half: two 5:6:5 colours and two more between them.
#[inline(always)]
fn colours(word: u64, may_be_three: bool, out: &mut [[f32; 4]; 16]) {
    let c0 = (word & 0xffff) as u32;
    let c1 = ((word >> 16) & 0xffff) as u32;
    let p = [UNORM5[(c0 >> 11) as usize], UNORM6[((c0 >> 5) & 63) as usize], UNORM5[(c0 & 31) as usize], 1.0];
    let q = [UNORM5[(c1 >> 11) as usize], UNORM6[((c1 >> 5) & 63) as usize], UNORM5[(c1 & 31) as usize], 1.0];
    let table: [[f32; 4]; 4] = if !may_be_three || c0 > c1 {
        [
            p,
            q,
            [(p[0] * 2.0 + q[0]) / 3.0, (p[1] * 2.0 + q[1]) / 3.0, (p[2] * 2.0 + q[2]) / 3.0, 1.0],
            [(p[0] + q[0] * 2.0) / 3.0, (p[1] + q[1] * 2.0) / 3.0, (p[2] + q[2] * 2.0) / 3.0, 1.0],
        ]
    } else {
        [
            p,
            q,
            [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, (p[2] + q[2]) * 0.5, 1.0],
            [0.0; 4],
        ]
    };
    let mut idx = (word >> 32) as u32;
    for t in out.iter_mut() {
        *t = table[(idx & 3) as usize];
        idx >>= 2;
    }
}

/// BC4's block: two ends and six (or four, and the two extremes) between them.
#[inline(always)]
fn channel(word: u64, num: Num, c: usize, out: &mut [[f32; 4]; 16]) {
    let b0 = word as u8;
    let b1 = (word >> 8) as u8;
    let signed = num == Num::Snorm;
    let (p, q, eight) = if signed {
        (SNORM8[b0 as usize], SNORM8[b1 as usize], (b0 as i8) > (b1 as i8))
    } else {
        (UNORM8[b0 as usize], UNORM8[b1 as usize], b0 > b1)
    };
    let table: [f32; 8] = if eight {
        [
            p,
            q,
            (p * 6.0 + q) / 7.0,
            (p * 5.0 + q * 2.0) / 7.0,
            (p * 4.0 + q * 3.0) / 7.0,
            (p * 3.0 + q * 4.0) / 7.0,
            (p * 2.0 + q * 5.0) / 7.0,
            (p + q * 6.0) / 7.0,
        ]
    } else {
        [
            p,
            q,
            (p * 4.0 + q) / 5.0,
            (p * 3.0 + q * 2.0) / 5.0,
            (p * 2.0 + q * 3.0) / 5.0,
            (p + q * 4.0) / 5.0,
            if signed { -1.0 } else { 0.0 },
            1.0,
        ]
    };
    let mut idx = word >> 16;
    for t in out.iter_mut() {
        t[c] = table[(idx & 7) as usize];
        idx >>= 3;
    }
}

/// BC7, mode 6 (bits 0..7 = 0x40): seven bits and a shared low bit for each end's channels.
#[inline(always)]
fn bc7_mode6(b: &[u8]) -> Option<[[f32; 4]; 16]> {
    if b[0] & 0x7f != 0x40 {
        return None;
    }
    let lo = load_u64(b);
    let hi = load_u64(&b[8..]);
    let p0 = (lo >> 63) as u32;
    let p1 = (hi & 1) as u32;
    let e0 = [
        (((lo >> 7) & 0x7f) as u32) << 1 | p0,
        (((lo >> 21) & 0x7f) as u32) << 1 | p0,
        (((lo >> 35) & 0x7f) as u32) << 1 | p0,
        (((lo >> 49) & 0x7f) as u32) << 1 | p0,
    ];
    let e1 = [
        (((lo >> 14) & 0x7f) as u32) << 1 | p1,
        (((lo >> 28) & 0x7f) as u32) << 1 | p1,
        (((lo >> 42) & 0x7f) as u32) << 1 | p1,
        (((lo >> 56) & 0x7f) as u32) << 1 | p1,
    ];

    let base = [
        e0[0] as i32 * 64 + 32,
        e0[1] as i32 * 64 + 32,
        e0[2] as i32 * 64 + 32,
        e0[3] as i32 * 64 + 32,
    ];
    let diff = [
        e1[0] as i32 - e0[0] as i32,
        e1[1] as i32 - e0[1] as i32,
        e1[2] as i32 - e0[2] as i32,
        e1[3] as i32 - e0[3] as i32,
    ];

    let interp = |w: i32| -> [f32; 4] {
        [
            UNORM8[((base[0] + diff[0] * w) >> 6) as u8 as usize],
            UNORM8[((base[1] + diff[1] * w) >> 6) as u8 as usize],
            UNORM8[((base[2] + diff[2] * w) >> 6) as u8 as usize],
            UNORM8[((base[3] + diff[3] * w) >> 6) as u8 as usize],
        ]
    };

    let mut out = [[0.0; 4]; 16];
    out[0] = interp(OF_64[((hi >> 1) & 7) as usize] as i32);
    let mut wbits = hi >> 4;
    for t in &mut out[1..] {
        *t = interp(OF_64[(wbits & 0xf) as usize] as i32);
        wbits >>= 4;
    }
    Some(out)
}

#[inline(always)]
fn bc6_unquant_unsigned(raw: u32) -> i32 {
    match raw {
        0 => 0,
        1023 => 0xffff,
        v => (((v as i32) << 16) + 0x8000) >> 10,
    }
}

#[inline(always)]
fn bc6_unquant_signed(raw: u32) -> i32 {
    let v = ((raw as i32) << 22) >> 22;
    let size = match v.abs() {
        0 => 0,
        511.. => 0x7fff,
        a => ((a << 15) + 0x4000) >> 9,
    };
    if v < 0 { -size } else { size }
}

/// BC6H, mode 3 (bits 00011).
#[inline(always)]
fn half_floats(b: &[u8], signed: bool) -> Option<[[f32; 4]; 16]> {
    if b[0] & 0x1f != 3 {
        return None;
    }
    let lo = load_u64(b);
    let hi = load_u64(&b[8..]);
    let r0 = ((lo >> 5) & 0x3ff) as u32;
    let g0 = ((lo >> 15) & 0x3ff) as u32;
    let b0 = ((lo >> 25) & 0x3ff) as u32;
    let r1 = ((lo >> 35) & 0x3ff) as u32;
    let g1 = ((lo >> 45) & 0x3ff) as u32;
    let b1 = (((lo >> 55) | (hi << 9)) & 0x3ff) as u32;

    let mut out = [[1.0; 4]; 16];
    let mut wbits = hi >> 4;
    if !signed {
        let e0 = [bc6_unquant_unsigned(r0), bc6_unquant_unsigned(g0), bc6_unquant_unsigned(b0)];
        let e1 = [bc6_unquant_unsigned(r1), bc6_unquant_unsigned(g1), bc6_unquant_unsigned(b1)];
        let base = [e0[0] * 64 + 32, e0[1] * 64 + 32, e0[2] * 64 + 32];
        let diff = [e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]];
        let interp = |w: i32| -> [f32; 4] {
            let vr = (base[0] + diff[0] * w) >> 6;
            let vg = (base[1] + diff[1] * w) >> 6;
            let vb = (base[2] + diff[2] * w) >> 6;
            [
                f16_finite_to_f32((vr * 31 >> 6) as u16),
                f16_finite_to_f32((vg * 31 >> 6) as u16),
                f16_finite_to_f32((vb * 31 >> 6) as u16),
                1.0,
            ]
        };
        out[0] = interp(OF_64[((hi >> 1) & 7) as usize] as i32);
        for t in &mut out[1..] {
            *t = interp(OF_64[(wbits & 0xf) as usize] as i32);
            wbits >>= 4;
        }
    } else {
        let e0 = [bc6_unquant_signed(r0), bc6_unquant_signed(g0), bc6_unquant_signed(b0)];
        let e1 = [bc6_unquant_signed(r1), bc6_unquant_signed(g1), bc6_unquant_signed(b1)];
        let base = [e0[0] * 64 + 32, e0[1] * 64 + 32, e0[2] * 64 + 32];
        let diff = [e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]];
        let finish = |v: i32| -> f32 {
            // Branchless sign bit + magnitude (|v| <= 0x7fff, never overflows).
            let half = ((v.abs() * 31) >> 5) | ((v >> 31) & 0x8000);
            f16_finite_to_f32(half as u16)
        };
        let interp = |w: i32| -> [f32; 4] {
            [
                finish((base[0] + diff[0] * w) >> 6),
                finish((base[1] + diff[1] * w) >> 6),
                finish((base[2] + diff[2] * w) >> 6),
                1.0,
            ]
        };
        out[0] = interp(OF_64[((hi >> 1) & 7) as usize] as i32);
        for t in &mut out[1..] {
            *t = interp(OF_64[(wbits & 0xf) as usize] as i32);
            wbits >>= 4;
        }
    }
    Some(out)
}
