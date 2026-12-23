// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The simulated GPU's texture unit: linear 2D images, read from the 32-byte headers and
//! samplers in memory. It decodes them from clc797tex.h's bit positions on its own, so a
//! field Satin puts in the wrong place shows up as a wrong texel here.
use super::Gpu;

fn field(h: &[u32; 8], hi: u32, lo: u32) -> u32 {
    let w = (lo / 32) as usize;
    let v = h[w] as u64 | (h.get(w + 1).copied().unwrap_or(0) as u64) << 32;
    ((v >> (lo % 32)) & ((1u64 << (hi - lo + 1)) - 1)) as u32
}

pub struct Image {
    h: [u32; 8],
    va: u64,
    pitch: u64,
    pub width: i64,
    pub height: i64,
    /// Channels and bits per channel in memory.
    channels: usize,
    bits: usize,
    /// 1 SNORM, 2 UNORM, 3 SINT, 4 UINT, 7 FLOAT.
    num: u32,
}

fn half_to_f32(h: u16) -> f32 {
    super::half_bits_to_f32(h)
}

impl Image {
    pub fn load(gpu: &Gpu, handle: u32) -> Image {
        let (pool, max) = gpu.header_pool;
        let i = handle & 0xf_ffff;
        assert!(pool != 0 && i != 0 && i <= max, "texture header {i} (pool {pool:#x}, last {max})");
        let h: [u32; 8] = core::array::from_fn(|w| gpu.r32(pool + 32 * i as u64 + 4 * w as u64));
        assert_eq!(field(&h, 87, 85), 2, "HEADER_VERSION is SELECT_PITCH");
        assert_eq!(field(&h, 154, 151), 7, "TEXTURE_TYPE is TWO_D_NO_MIPMAP");
        assert_eq!(field(&h, 191, 191), 1, "NORMALIZED_COORDS");
        let (channels, bits) = match field(&h, 6, 0) {
            0x01 => (4, 32),
            0x03 => (4, 16),
            0x04 => (2, 32),
            0x08 => (4, 8),
            0x0c => (2, 16),
            0x0f => (1, 32),
            0x18 => (2, 8),
            0x1b => (1, 16),
            0x1d => (1, 8),
            c => panic!("COMPONENTS {c:#x}"),
        };
        let num = field(&h, 9, 7);
        assert!([field(&h, 12, 10), field(&h, 15, 13), field(&h, 18, 16)] == [num; 3], "one data type");
        Image {
            va: (field(&h, 63, 37) as u64) << 5 | (field(&h, 80, 64) as u64) << 32,
            pitch: (field(&h, 111, 96) as u64) << 5,
            width: field(&h, 144, 128) as i64 + 1,
            height: field(&h, 175, 160) as i64 + 1,
            h,
            channels,
            bits,
            num,
        }
    }

    fn inside(&self, x: i64, y: i64) -> bool {
        (0..self.width).contains(&x) && (0..self.height).contains(&y)
    }

    fn at(&self, x: i64, y: i64, c: usize) -> u64 {
        self.va + y as u64 * self.pitch + (x as usize * self.channels + c) as u64 * self.bits as u64 / 8
    }

    /// One texel's four channels as 32-bit shader values (0 outside the image).
    pub fn texel(&self, gpu: &Gpu, x: i64, y: i64) -> [u32; 4] {
        if !self.inside(x, y) {
            return [0; 4];
        }
        let max = (1u64 << self.bits.min(31)) as f32;
        let raw: Vec<u32> = (0..self.channels)
            .map(|c| {
                let va = self.at(x, y, c);
                let v = gpu.r32(va & !3) >> (8 * (va & 3));
                if self.bits == 32 { v } else { v & ((1 << self.bits) - 1) }
            })
            .collect();
        let signed = |v: u32| ((v << (32 - self.bits)) as i32) >> (32 - self.bits);
        let shader = |v: u32| match (self.num, self.bits) {
            (1, _) => (signed(v) as f32 / (max / 2.0 - 1.0)).max(-1.0).to_bits(),
            (2, _) => (v as f32 / (max - 1.0)).to_bits(),
            (3, _) => signed(v) as u32,
            (4, _) | (7, 32) => v,
            (7, 16) => half_to_f32(v as u16).to_bits(),
            n => panic!("data type {n:?}"),
        };
        assert_eq!(field(&self.h, 150, 150), 0, "sRGB is not simulated");
        core::array::from_fn(|c| match field(&self.h, 21 + 3 * c as u32, 19 + 3 * c as u32) {
            0 => 0,
            s @ 2..=5 => shader(raw[s as usize - 2]),
            6 => 1,
            7 => 1f32.to_bits(),
            s => panic!("SOURCE {s}"),
        })
    }

    /// SUST.P: converts and writes the channels the format has; nothing outside.
    pub fn store(&self, gpu: &mut Gpu, x: i64, y: i64, v: [u32; 4]) {
        if !self.inside(x, y) {
            return;
        }
        let max = (1u64 << self.bits.min(31)) as f32 - 1.0;
        for (c, &v) in v.iter().enumerate().take(self.channels) {
            let f = f32::from_bits(v);
            let raw = match (self.num, self.bits) {
                (2, _) => (f.clamp(0.0, 1.0) * max).round_ties_even() as u32,
                (1, _) => (f.clamp(-1.0, 1.0) * (max / 2.0).floor()).round_ties_even() as i32 as u32,
                (7, 16) => sex_bobbin::tensor::f32_to_f16(f) as u32,
                _ => v,
            };
            let va = self.at(x, y, c);
            let mask = if self.bits == 32 { u32::MAX } else { (1 << self.bits) - 1 };
            let s = 8 * (va & 3);
            let old = gpu.r32(va & !3);
            gpu.w32(va & !3, old & !(mask << s) | (raw & mask) << s);
        }
    }
}

pub struct Sampler([u32; 8]);

impl Sampler {
    pub fn load(gpu: &Gpu, handle: u32) -> Sampler {
        let (pool, max) = gpu.sampler_pool;
        let i = handle >> 20;
        assert!(pool != 0 && i != 0 && i <= max, "sampler {i} (pool {pool:#x}, last {max})");
        Sampler(core::array::from_fn(|w| gpu.r32(pool + 32 * i as u64 + 4 * w as u64)))
    }

    /// Texel (x, y) under the address modes, or the border colour.
    fn fetch(&self, gpu: &Gpu, m: &Image, x: i64, y: i64) -> [u32; 4] {
        let wrap = |mode: u32, i: i64, n: i64| match mode {
            0 => Some(i.rem_euclid(n)),
            1 => Some((n - 1) - (i.rem_euclid(2 * n) - (n - 1)).abs() + (i.rem_euclid(2 * n) >= n) as i64),
            2 => Some(i.clamp(0, n - 1)),
            3 => (0..n).contains(&i).then_some(i),
            _ => panic!("address mode {mode}"),
        };
        match (wrap(self.0[0] & 7, x, m.width), wrap(self.0[0] >> 3 & 7, y, m.height)) {
            (Some(x), Some(y)) => m.texel(gpu, x, y),
            _ => [self.0[4], self.0[5], self.0[6], self.0[7]],
        }
    }

    /// The texel position in 1/256ths, as the filter sees it.
    fn position(&self, m: &Image, u: f32, v: f32) -> (i64, i64) {
        let scale = |c: f32, n: i64| {
            let t = if self.0[1] >> 25 & 1 == 1 { c } else { c * n as f32 };
            (t * 256.0).floor() as i64
        };
        (scale(u, m.width), scale(v, m.height))
    }

    pub fn sample(&self, gpu: &Gpu, m: &Image, u: f32, v: f32) -> [u32; 4] {
        let (x, y) = self.position(m, u, v);
        // One level: MAG and MIN must agree for the choice not to matter.
        let filter = self.0[1] & 7;
        assert_eq!(filter, self.0[1] >> 4 & 3, "MAG and MIN filters");
        if filter == 1 {
            return self.fetch(gpu, m, x >> 8, y >> 8);
        }
        let (x, y) = (x - 128, y - 128);
        let (a, b) = ((x & 255) as f32 / 256.0, (y & 255) as f32 / 256.0);
        let t: Vec<[u32; 4]> = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|&(i, j)| self.fetch(gpu, m, (x >> 8) + i, (y >> 8) + j)).collect();
        core::array::from_fn(|c| {
            let [p, q, r, s] = core::array::from_fn(|k| f32::from_bits(t[k][c]));
            ((p + (q - p) * a) * (1.0 - b) + (r + (s - r) * a) * b).to_bits()
        })
    }

    pub fn gather(&self, gpu: &Gpu, m: &Image, u: f32, v: f32, c: usize) -> [u32; 4] {
        let (x, y) = self.position(m, u, v);
        let (i, j) = ((x - 128) >> 8, (y - 128) >> 8);
        [(i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j)].map(|(x, y)| self.fetch(gpu, m, x, y)[c])
    }
}
