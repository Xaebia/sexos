// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The image shaders' cases: texels, samplers, and what each shader must give, worked
//! out here in whole eighths of a texel so every filtered value is exact.

use alloc::vec;
use alloc::vec::Vec;

use super::lang::{Case, Image, Sampler, EXACT};

const REPEAT: u32 = 0;
const MIRROR: u32 = 1;
const EDGE: u32 = 2;
const BORDER: u32 = 3;
/// Untouched memory: row padding, and texels no thread stores.
const PAD: u32 = 0xdead_beef;
const W: i32 = 8;
const H: i32 = 4;

type Texel = [f32; 4];

/// A texture of `W` x `H` texels under one sampler's address modes.
struct Tex<'a> {
    texel: &'a dyn Fn(i32, i32) -> Texel,
    address: [u32; 2],
    border: Texel,
}

fn wrap(mode: u32, i: i32, n: i32) -> Option<i32> {
    match mode {
        REPEAT => Some(i.rem_euclid(n)),
        MIRROR => {
            let m = i.rem_euclid(2 * n);
            Some(if m < n { m } else { 2 * n - 1 - m })
        }
        EDGE => Some(i.clamp(0, n - 1)),
        _ => (0..n).contains(&i).then_some(i),
    }
}

impl Tex<'_> {
    fn at(&self, x: i32, y: i32) -> Texel {
        match (wrap(self.address[0], x, W), wrap(self.address[1], y, H)) {
            (Some(x), Some(y)) => (self.texel)(x, y),
            _ => self.border,
        }
    }
    /// Nearest texel to (x, y), in eighths of a texel.
    fn nearest(&self, x: i32, y: i32) -> Texel {
        self.at(x.div_euclid(8), y.div_euclid(8))
    }
    /// Bilinear filter at (x, y), in eighths of a texel.
    fn linear(&self, x: i32, y: i32) -> Texel {
        let (x, y) = (x - 4, y - 4);
        let (i, j) = (x.div_euclid(8), y.div_euclid(8));
        let (a, b) = (x.rem_euclid(8) as f32 / 8.0, y.rem_euclid(8) as f32 / 8.0);
        let (t00, t10, t01, t11) = (self.at(i, j), self.at(i + 1, j), self.at(i, j + 1), self.at(i + 1, j + 1));
        core::array::from_fn(|c| (t00[c] * (1.0 - a) + t10[c] * a) * (1.0 - b) + (t01[c] * (1.0 - a) + t11[c] * a) * b)
    }
    /// textureGather's order: (0,1), (1,1), (1,0), (0,0).
    fn gather(&self, x: i32, y: i32, c: usize) -> Texel {
        let (i, j) = ((x - 4).div_euclid(8), (y - 4).div_euclid(8));
        [self.at(i, j + 1)[c], self.at(i + 1, j + 1)[c], self.at(i + 1, j)[c], self.at(i, j)[c]]
    }
}

/// An image's memory: `rows` of `texels` words, padded to `pitch` words.
fn lay_out(width: i32, height: i32, pitch: usize, texel: impl Fn(i32, i32) -> Vec<u32>) -> Vec<u32> {
    let mut m = vec![PAD; pitch * height as usize];
    for y in 0..height {
        let row: Vec<u32> = (0..width).flat_map(|x| texel(x, y)).collect();
        m[pitch * y as usize..][..row.len()].copy_from_slice(&row);
    }
    m
}

const RGBA8: u32 = 37;
const RGBA16F: u32 = 97;
const R32UI: u32 = 98;
const RGBA32F: u32 = 109;

pub fn cases() -> Vec<Case> {
    vec![sample(), separate(), store()]
}

fn bits(t: Texel) -> [u32; 4] {
    t.map(f32::to_bits)
}

fn sample() -> Case {
    let texel = |x: i32, y: i32| -> Texel { [(x * 16 + y) as f32, (100 - x * y) as f32, ((x ^ y) * 8) as f32, (y * 4 - x) as f32] };
    let smooth = Tex { texel: &texel, address: [REPEAT, MIRROR], border: [0.0; 4] };
    let edge = [5.0, -6.0, 7.0, 0.5];
    let blocky = Tex { texel: &texel, address: [EDGE, BORDER], border: edge };
    let mut want: Vec<u32> = Vec::new();
    for i in 0..64i32 {
        // (i % 16) * 0.75 - 2 and (i / 16) * 1.25 - 1 texels.
        let (x, y) = (i % 16 * 6 - 16, i / 16 * 10 - 8);
        let (tx, ty) = (i % 7, 1 + i % 3);
        let filtered = bits(smooth.linear(x, y));
        want.extend(filtered);
        want.extend(bits(blocky.nearest(x + 1, y + 1)));
        want.extend(bits(smooth.gather(x + 1, y + 1, 1)));
        want.extend(bits(texel(tx, ty)));
        want.extend(bits(texel(tx + 1, ty - 1)));
        want.extend(bits([8.0, 4.0, 8.0, 4.0]));
        want.extend(filtered);
        want.extend(bits(texel(tx, ty)));
    }
    let image = |slot| Image { slot, texels: 1, width: 8, height: 4, pitch: 256, format: RGBA32F };
    let n = want.len();
    Case {
        name: "image_sample",
        spirv: super::image_sample(),
        buffers: vec![vec![0; n], lay_out(W, H, 64, |x, y| bits(texel(x, y)).to_vec())],
        checks: vec![(0, want, vec![EXACT; n])],
        addresses: Vec::new(),
        images: vec![image(2), image(3)],
        samplers: vec![
            Sampler { slot: 2, linear: true, address: smooth.address, border: [0; 4] },
            Sampler { slot: 3, linear: false, address: blocky.address, border: bits(edge) },
        ],
    }
}

fn separate() -> Case {
    let byte = |x: i32, y: i32| (x + 8 * y) as u32 * 0x0705_0301 + 0x1000_0040;
    let bytes = |x: i32, y: i32| -> Texel { byte(x, y).to_le_bytes().map(f32::from) };
    // One channel: green and blue read 0, alpha 1.
    let height = |x: i32, y: i32| -> f32 { (x * x - 8 * y) as f32 };
    let float = |x: i32, y: i32| -> Texel { [height(x, y), 0.0, 0.0, 1.0] };
    // Opaque red: green and blue agree with what the one-channel image reads as.
    let b = Tex { texel: &bytes, address: [BORDER, BORDER], border: [255.0, 0.0, 0.0, 255.0] };
    let n = Tex { texel: &float, address: [BORDER, BORDER], border: [1.0, 0.0, 0.0, 1.0] };
    let m = Tex { texel: &float, address: [MIRROR, REPEAT], border: [0.0; 4] };
    let mut want: Vec<u32> = Vec::new();
    for i in 0..64i32 {
        let (x, y) = ((i % 16 - 4) * 8, (i / 16 * 2 - 2) * 8);
        want.extend(b.nearest(x + 4, y + 4).map(|v| v as u32));
        want.extend(bits(m.linear(x + 2, y + 2)));
        want.extend(bits(n.nearest(x + 3, y + 3)));
        want.extend([byte(i & 7, i >> 3 & 3), 0, 0, 1]);
    }
    let len = want.len();
    let one = 1f32.to_bits();
    Case {
        name: "image_separate",
        spirv: super::image_separate(),
        buffers: vec![
            vec![0; len],
            lay_out(W, H, 8, |x, y| vec![byte(x, y)]),
            lay_out(W, H, 64, |x, y| vec![height(x, y).to_bits()]),
        ],
        checks: vec![(0, want, vec![EXACT; len])],
        addresses: Vec::new(),
        // Set 1 follows set 0's bindings: samplers at 5 and 6, the integer view of the
        // bytes at 7.
        images: vec![
            Image { slot: 3, texels: 1, width: 8, height: 4, pitch: 32, format: RGBA8 },
            Image { slot: 4, texels: 2, width: 8, height: 4, pitch: 256, format: 100 },
            Image { slot: 7, texels: 1, width: 8, height: 4, pitch: 32, format: R32UI },
        ],
        samplers: vec![
            Sampler { slot: 5, linear: false, address: [BORDER; 2], border: [one, 0, 0, one] },
            Sampler { slot: 6, linear: true, address: m.address, border: [0; 4] },
        ],
    }
}

fn store() -> Case {
    let colour = |x: i32, y: i32| (x + 8 * y) as u32 * 0x0301_0204 + 0x0010_2000;
    let word = |x: i32, y: i32| (x * 1000 + y * 77) as u32;
    let inverted = |x: i32, y: i32| {
        let [r, g, b, a] = colour(x, y).to_le_bytes();
        u32::from_le_bytes([255 - b, 255 - g, 255 - r, 255 - a])
    };
    let stored = |x: i32, y: i32| word(x, y) * 3 + (x + 8 * y) as u32;
    let half = crate::tensor::f32_to_f16;
    let halves = |x: i32, y: i32| {
        let i = x + 8 * y;
        if i % 3 != 0 {
            return vec![PAD; 2];
        }
        let h = [i as f32 * 0.25, -(i as f32), 0.5, 1.0].map(half);
        vec![h[0] as u32 | (h[1] as u32) << 16, h[2] as u32 | (h[3] as u32) << 16]
    };
    let mut want: Vec<u32> = Vec::new();
    for i in 0..64i32 {
        let (x, y) = (i & 7, i >> 3);
        want.extend(colour(x, y).to_le_bytes().map(u32::from));
        want.extend([word(x, y), stored(7 - x, 7 - y), 8, 8]);
    }
    let image = |slot: u32, format| Image { slot, texels: slot as usize - 4, width: 8, height: 8, pitch: 64, format };
    let (inv, sto, hal) = (lay_out(8, 8, 16, |x, y| vec![inverted(x, y)]), lay_out(8, 8, 16, |x, y| vec![stored(x, y)]), lay_out(8, 8, 16, halves));
    Case {
        name: "image_store",
        spirv: super::image_store(),
        buffers: vec![
            vec![0; want.len()],
            lay_out(8, 8, 16, |x, y| vec![colour(x, y)]),
            vec![PAD; 128],
            lay_out(8, 8, 16, |x, y| vec![word(x, y)]),
            vec![PAD; 128],
        ],
        checks: vec![(0, want, vec![EXACT; 512]), (2, inv, vec![EXACT; 128]), (3, sto, vec![EXACT; 128]), (4, hal, vec![EXACT; 128])],
        addresses: Vec::new(),
        images: vec![image(5, RGBA8), image(6, RGBA8), image(7, R32UI), image(8, RGBA16F)],
        samplers: Vec::new(),
    }
}
