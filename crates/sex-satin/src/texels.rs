// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What packed and compressed texels hold, worked out on the CPU: the reference the
//! texture unit is checked against. From the Khronos Data Format Specification (BC1 to
//! BC7) and Vulkan's packed formats. Of BC6H only the one-region mode with 10-bit ends
//! and of BC7 only mode 6 are decoded.

use sex_bobbin::tensor::f16_to_f32;

use crate::image::{Num, Pack};

fn bits(b: &[u8], from: usize, n: usize) -> u32 {
    (0..n).fold(0, |v, k| v | u32::from(b[(from + k) / 8] >> ((from + k) % 8) & 1) << k)
}

/// A float with 5 bits of exponent, `m` of mantissa and no sign.
fn small_float(v: u32, m: u32) -> f32 {
    f16_to_f32((v << (10 - m)) as u16)
}

/// One 32-bit packed texel; `None` for a format of another kind. Alpha is 1 where there
/// is none, and integers come as their bits.
pub fn packed(pack: Pack, num: Num, v: u32) -> Option<[f32; 4]> {
    Some(match pack {
        Pack::Rgb10a2 => {
            let c = [v & 1023, v >> 10 & 1023, v >> 20 & 1023, v >> 30];
            match num {
                Num::Unorm => [c[0] as f32 / 1023.0, c[1] as f32 / 1023.0, c[2] as f32 / 1023.0, c[3] as f32 / 3.0],
                _ => c.map(f32::from_bits),
            }
        }
        Pack::Rg11b10 => [small_float(v & 2047, 6), small_float(v >> 11 & 2047, 6), small_float(v >> 22, 5), 1.0],
        Pack::Rgb9e5 => {
            // 2^(e - 15 - 9), as a float's own exponent.
            let scale = f32::from_bits((v >> 27) + 127 - 24 << 23);
            let c = |s: u32| (v >> s & 511) as f32 * scale;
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
        Pack::Bc1 => colours(&b[..8], true, &mut out),
        Pack::Bc2 => {
            colours(&b[8..], false, &mut out);
            for (i, t) in out.iter_mut().enumerate() {
                t[3] = bits(b, 4 * i, 4) as f32 / 15.0;
            }
        }
        Pack::Bc3 => {
            colours(&b[8..], false, &mut out);
            channel(&b[..8], Num::Unorm, 3, &mut out);
        }
        Pack::Bc4 => channel(&b[..8], num, 0, &mut out),
        Pack::Bc5 => {
            channel(&b[..8], num, 0, &mut out);
            channel(&b[8..], num, 1, &mut out);
        }
        Pack::Bc6 { signed } => return half_floats(b, signed),
        Pack::Bc7 => {
            if bits(b, 0, 7) != 0x40 {
                return None;
            }
            // Mode 6: seven bits and a shared low bit for each end's channels.
            let end = |c: usize, e: usize| bits(b, 7 + 14 * c + 7 * e, 7) << 1 | bits(b, 63 + e, 1);
            for (t, w) in out.iter_mut().zip(weights(b)) {
                *t = core::array::from_fn(|c| ((end(c, 0) * (64 - w) + end(c, 1) * w + 32) >> 6) as f32 / 255.0);
            }
        }
        _ => return None,
    }
    Some(out)
}

/// BC1's half: two 5:6:5 colours and two more between them.
fn colours(b: &[u8], may_be_three: bool, out: &mut [[f32; 4]; 16]) {
    let ends = [bits(b, 0, 16), bits(b, 16, 16)];
    let [p, q] = ends.map(|v| [(v >> 11) as f32 / 31.0, (v >> 5 & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0]);
    let between = |s: f32, t: f32, n: f32| core::array::from_fn(|c| (p[c] * s + q[c] * t) / n);
    let table: [[f32; 4]; 4] = if !may_be_three || ends[0] > ends[1] {
        [p, q, between(2.0, 1.0, 3.0), between(1.0, 2.0, 3.0)]
    } else {
        [p, q, between(1.0, 1.0, 2.0), [0.0; 4]]
    };
    for (i, t) in out.iter_mut().enumerate() {
        *t = table[bits(b, 32 + 2 * i, 2) as usize];
    }
}

/// BC4's block: two ends and six (or four, and the two extremes) between them.
fn channel(b: &[u8], num: Num, c: usize, out: &mut [[f32; 4]; 16]) {
    let signed = num == Num::Snorm;
    let end = |v: u8| if signed { f32::from((v as i8).max(-127)) / 127.0 } else { f32::from(v) / 255.0 };
    let (p, q) = (end(b[0]), end(b[1]));
    let eight = if signed { b[0] as i8 > b[1] as i8 } else { b[0] > b[1] };
    for (i, t) in out.iter_mut().enumerate() {
        let k = bits(b, 16 + 3 * i, 3) as f32;
        t[c] = match k as u32 {
            0 => p,
            1 => q,
            _ if eight => (p * (8.0 - k) + q * (k - 1.0)) / 7.0,
            6 => if signed { -1.0 } else { 0.0 },
            7 => 1.0,
            _ => (p * (6.0 - k) + q * (k - 1.0)) / 5.0,
        };
    }
}

/// The weight of the second end at each texel: four bits each from bit 65 on, the
/// first's high bit (0) left out.
fn weights(b: &[u8]) -> [u32; 16] {
    const OF_64: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    core::array::from_fn(|i| OF_64[if i == 0 { bits(b, 65, 3) } else { bits(b, 64 + 4 * i, 4) } as usize])
}

/// BC6H, mode 3 (bits 00011).
fn half_floats(b: &[u8], signed: bool) -> Option<[[f32; 4]; 16]> {
    if bits(b, 0, 5) != 3 {
        return None;
    }
    let end = |c: usize, e: usize| {
        let v = bits(b, 5 + 30 * e + 10 * c, 10) as i32;
        if !signed {
            return match v {
                0 => 0,
                1023 => 0xffff,
                v => ((v << 16) + 0x8000) >> 10,
            };
        }
        let v = v << 22 >> 22;
        let size = match v.abs() {
            0 => 0,
            511.. => 0x7fff,
            v => ((v << 15) + 0x4000) >> 9,
        };
        if v < 0 { -size } else { size }
    };
    let mut out = [[1.0; 4]; 16];
    for (t, w) in out.iter_mut().zip(weights(b)) {
        for (c, t) in t.iter_mut().enumerate().take(3) {
            let v = (end(c, 0) * (64 - w as i32) + end(c, 1) * w as i32 + 32) >> 6;
            let half = if !signed {
                v * 31 >> 6
            } else if v < 0 {
                (-v * 31 >> 5) | 0x8000
            } else {
                v * 31 >> 5
            };
            *t = f16_to_f32(half as u16);
        }
    }
    Some(out)
}
