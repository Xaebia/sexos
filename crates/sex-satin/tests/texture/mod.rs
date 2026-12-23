// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The simulated GPU's texture unit: linear 2D images and block-linear ones of every
//! shape, read from the 32-byte headers and samplers in memory. It decodes them from clc797tex.h's bit positions on its own, so a
//! field Satin puts in the wrong place shows up as a wrong texel here.
use super::Gpu;
use sex_satin::image::{Num, Pack};

fn field(h: &[u32; 8], hi: u32, lo: u32) -> u32 {
    let w = (lo / 32) as usize;
    let v = h[w] as u64 | (h.get(w + 1).copied().unwrap_or(0) as u64) << 32;
    ((v >> (lo % 32)) & ((1u64 << (hi - lo + 1)) - 1)) as u32
}

/// Shapes, as TEXTURE_TYPE and instructions number them (a cube array is 8 in one and 7
/// in the other).
const D1: u32 = 0;
const D3: u32 = 2;
const CUBE: u32 = 3;
const D1_ARRAY: u32 = 4;
const CUBE_ARRAY: u32 = 7;

/// A texel's place: x, y, z and the layer (a cube's faces are layers).
pub type At = ([i64; 3], i64);

pub struct Image {
    h: [u32; 8],
    va: u64,
    /// 0 for a block-linear image.
    pitch: u64,
    dim: u32,
    size: [i64; 3],
    layers: i64,
    /// The levels in memory, and the first and last the view shows.
    levels: u32,
    view: (u32, u32),
    /// Channels and bits per channel in memory.
    channels: usize,
    bits: usize,
    /// 1 SNORM, 2 UNORM, 3 SINT, 4 UINT, 7 FLOAT.
    num: u32,
    /// Texels that are not separate channels, and a compressed block's side.
    pack: Pack,
    side: i64,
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
        let tiled = match field(&h, 87, 85) {
            2 => {
                assert_eq!(field(&h, 154, 151), 7, "TEXTURE_TYPE is TWO_D_NO_MIPMAP");
                false
            }
            3 => true,
            v => panic!("HEADER_VERSION {v}"),
        };
        assert_eq!(field(&h, 191, 191), 1, "NORMALIZED_COORDS");
        let components = field(&h, 6, 0);
        // The unit reads these as one 32-bit word, or as blocks of 64 or 128 bits.
        let (pack, side) = match components {
            0x09 => (Pack::Rgb10a2, 1),
            0x20 => (Pack::Rgb9e5, 1),
            0x21 => (Pack::Rg11b10, 1),
            0x24 => (Pack::Bc1, 4),
            0x25 => (Pack::Bc2, 4),
            0x26 => (Pack::Bc3, 4),
            0x27 => (Pack::Bc4, 4),
            0x28 => (Pack::Bc5, 4),
            0x10 => (Pack::Bc6 { signed: true }, 4),
            0x11 => (Pack::Bc6 { signed: false }, 4),
            0x17 => (Pack::Bc7, 4),
            _ => (Pack::Plain, 1),
        };
        let (channels, bits) = match components {
            0x09 | 0x20 | 0x21 => (1, 32),
            0x24 | 0x27 => (2, 32),
            0x10 | 0x11 | 0x17 | 0x25 | 0x26 | 0x28 => (4, 32),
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
        let dim = match field(&h, 154, 151) {
            7 => 1,
            8 => CUBE_ARRAY,
            t @ 0..=5 => t,
            t => panic!("TEXTURE_TYPE {t}"),
        };
        let depth = if tiled { field(&h, 189, 176) as i64 + 1 } else { 1 };
        let high = (field(&h, 80, 64) as u64) << 32;
        let (width, height) = (field(&h, 144, 128) as i64 + 1, field(&h, 175, 160) as i64 + 1);
        assert!(dim & 3 != D1 || height == 1, "a 1D image has one row");
        Image {
            va: high | if tiled { (field(&h, 63, 41) as u64) << 9 } else { (field(&h, 63, 37) as u64) << 5 },
            pitch: if tiled { 0 } else { (field(&h, 111, 96) as u64) << 5 },
            dim,
            size: [width, height, if dim == D3 { depth } else { 1 }],
            layers: match dim {
                D3 => 1,
                CUBE | CUBE_ARRAY => 6 * depth,
                _ => depth,
            },
            levels: if tiled { field(&h, 127, 124) + 1 } else { 1 },
            view: if tiled { (field(&h, 227, 224), field(&h, 231, 228)) } else { (0, 0) },
            h,
            channels,
            bits,
            num,
            pack,
            side,
        }
    }

    /// The shape an instruction must name to read this image.
    pub fn dim(&self) -> u32 {
        self.dim
    }

    /// TXQ of TEX_HEADER_DIMENSION: the sides, then the layers; the levels last.
    pub fn query(&self, level: u32, comp: usize) -> u32 {
        if comp == 3 {
            return self.view.1 - self.view.0 + 1;
        }
        let n = self.size_at(level);
        let mut v = match self.dim & 3 {
            D1 => vec![n[0]],
            D3 => n.to_vec(),
            _ => n[..2].to_vec(),
        };
        if self.dim >= D1_ARRAY {
            v.push(if self.dim == CUBE_ARRAY { self.layers / 6 } else { self.layers });
        }
        v.get(comp).copied().unwrap_or(1) as u32
    }

    /// The size of a level of the view.
    fn size_at(&self, level: u32) -> [i64; 3] {
        self.size.map(|n| (n >> (level + self.view.0)).max(1))
    }

    fn inside(&self, level: u32, (p, layer): At) -> bool {
        let n = self.size_at(level);
        level + self.view.0 <= self.view.1 && (0..self.layers).contains(&layer) && (0..3).all(|k| (0..n[k]).contains(&p[k]))
    }

    /// Bytes of a level of the image in memory, and the logarithms of its blocks' GOBs
    /// down and back.
    fn blocks(&self, level: u32) -> ([u64; 3], u32, u32) {
        let mut n = self.size.map(|n| (n >> level).max(1) as u64);
        for n in &mut n[..2] {
            *n = n.div_ceil(self.side as u64);
        }
        let (mut y, mut z) = (field(&self.h, 101, 99), field(&self.h, 104, 102));
        // No block is more than twice as large as the level needs.
        while y > 0 && 8u64 << (y - 1) >= n[1] {
            y -= 1;
        }
        while z > 0 && 1u64 << (z - 1) >= n[2] {
            z -= 1;
        }
        let row = n[0] * (self.channels * self.bits / 8) as u64;
        ([row.next_multiple_of(64), n[1].next_multiple_of(8 << y), n[2].next_multiple_of(1 << z)], y, z)
    }

    fn at(&self, level: u32, ([x, y, z], layer): At, c: usize) -> u64 {
        let x = (x as usize * self.channels + c) as u64 * self.bits as u64 / 8;
        let (y, z) = (y as u64, z as u64);
        if self.pitch != 0 {
            return self.va + y * self.pitch + x;
        }
        assert_eq!((field(&self.h, 98, 96), field(&self.h, 108, 106), field(&self.h, 235, 232)), (0, 0, 0), "plain blocks, one sample");
        let bytes = |l: u32| self.blocks(l).0.iter().product::<u64>();
        let (_, y0, z0) = self.blocks(0);
        let stride = (0..self.levels).map(bytes).sum::<u64>().next_multiple_of(512 << (y0 + z0));
        let level = level + self.view.0;
        let start = self.va + layer as u64 * stride + (0..level).map(bytes).sum::<u64>();
        let ([w, h, _], ylog, zlog) = self.blocks(level);
        // Slabs of blocks, rows of blocks, blocks, slices of a block, GOBs of a slice.
        let (deep, tall) = (1u64 << zlog, 8u64 << ylog);
        let gobs = z / deep * deep * w * h + y / tall * tall * w * deep + x / 64 * 64 * tall * deep + (z % deep) * 64 * tall + (y % tall) / 8 * 512;
        start + gobs + in_gob(x, y)
    }

    /// One texel's four channels as 32-bit shader values (0 outside the image).
    pub fn texel(&self, gpu: &Gpu, level: u32, at: At) -> [u32; 4] {
        if !self.inside(level, at) {
            return [0; 4];
        }
        let source = |v: [f32; 4]| -> [u32; 4] {
            core::array::from_fn(|c| match field(&self.h, 21 + 3 * c as u32, 19 + 3 * c as u32) {
                0 => 0,
                s @ 2..=5 => v[s as usize - 2].to_bits(),
                7 => 1f32.to_bits(),
                s => panic!("SOURCE {s} of a packed format"),
            })
        };
        if self.pack != Pack::Plain {
            let num = match self.num {
                1 => Num::Snorm,
                2 => Num::Unorm,
                4 => Num::Uint,
                7 => Num::Float,
                n => panic!("data type {n}"),
            };
            let ([x, y, z], layer) = at;
            let start = self.at(level, ([x / self.side, y / self.side, z], layer), 0);
            let bytes: Vec<u8> = (0..self.channels as u64).flat_map(|w| gpu.r32(start + 4 * w).to_le_bytes()).collect();
            let mut v = if self.side == 1 {
                sex_satin::texels::packed(self.pack, num, gpu.r32(start)).expect("a packed texel")
            } else {
                sex_satin::texels::block(self.pack, num, &bytes).expect("a block")[(y % 4 * 4 + x % 4) as usize]
            };
            if field(&self.h, 150, 150) == 1 {
                for v in &mut v[..3] {
                    *v = if *v <= 0.04045 { *v / 12.92 } else { ((*v + 0.055) / 1.055).powf(2.4) };
                }
            }
            return source(v);
        }
        let max = (1u64 << self.bits.min(31)) as f32;
        let raw: Vec<u32> = (0..self.channels)
            .map(|c| {
                let va = self.at(level, at, c);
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

    /// SUATOM on a 32-bit texel: the old value, or 0 outside the image.
    pub fn atomic(&self, gpu: &mut Gpu, at: At, new: impl FnOnce(u32) -> u32) -> u32 {
        assert!(self.channels == 1 && self.bits == 32 && self.pack == Pack::Plain, "atomics need 32-bit texels");
        if !self.inside(0, at) {
            return 0;
        }
        let va = self.at(0, at, 0);
        let old = gpu.r32(va);
        gpu.w32(va, new(old));
        old
    }

    /// SUST.P: converts and writes the channels the format has; nothing outside.
    pub fn store(&self, gpu: &mut Gpu, at: At, v: [u32; 4]) {
        if !self.inside(0, at) {
            return;
        }
        assert!(self.pack == Pack::Plain, "stores of packed texels are not simulated");
        let max = (1u64 << self.bits.min(31)) as f32 - 1.0;
        for (c, &v) in v.iter().enumerate().take(self.channels) {
            let f = f32::from_bits(v);
            let raw = match (self.num, self.bits) {
                (2, _) => (f.clamp(0.0, 1.0) * max).round_ties_even() as u32,
                (1, _) => (f.clamp(-1.0, 1.0) * (max / 2.0).floor()).round_ties_even() as i32 as u32,
                (7, 16) => sex_bobbin::tensor::f32_to_f16(f) as u32,
                _ => v,
            };
            let va = self.at(0, at, c);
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

    /// The texel at `p` under the address modes, or the border colour. Past a cube face's
    /// edge the hardware goes on to the next face, which is not simulated.
    fn fetch(&self, gpu: &Gpu, m: &Image, level: u32, (p, layer): At) -> [u32; 4] {
        let wrap = |mode: u32, i: i64, n: i64| match mode {
            0 => Some(i.rem_euclid(n)),
            1 => Some((n - 1) - (i.rem_euclid(2 * n) - (n - 1)).abs() + (i.rem_euclid(2 * n) >= n) as i64),
            2 => Some(i.clamp(0, n - 1)),
            3 => (0..n).contains(&i).then_some(i),
            _ => panic!("address mode {mode}"),
        };
        let n = m.size_at(level);
        if m.dim & 3 == CUBE {
            assert!(m.inside(level, (p, layer)), "filter across a cube's edge");
        }
        let q: Vec<i64> = (0..3).filter_map(|k| if k < sides(m.dim) { wrap(self.0[0] >> (3 * k) & 7, p[k], n[k]) } else { Some(0) }).collect();
        match q[..] {
            [x, y, z] => m.texel(gpu, level, ([x, y, z], layer.clamp(0, m.layers - 1))),
            _ => [self.0[4], self.0[5], self.0[6], self.0[7]],
        }
    }

    /// The texel position in 1/256ths, as the filter sees it.
    fn position(&self, m: &Image, level: u32, u: [f32; 3]) -> [i64; 3] {
        let n = m.size_at(level);
        let raw = self.0[1] >> 25 & 1 == 1;
        assert!(!raw || m.levels == 1, "unnormalized coordinates work without mip levels only");
        core::array::from_fn(|k| if k < sides(m.dim) { ((if raw { u[k] } else { u[k] * n[k] as f32 }) * 256.0).floor() as i64 } else { 0 })
    }

    /// Filtered sample at `lod`.
    pub fn sample(&self, gpu: &Gpu, m: &Image, u: [f32; 3], layer: i64, lod: f32) -> [u32; 4] {
        let clamp = |shift: u32| (self.0[2] >> shift & 0xfff) as i64;
        let lod = ((lod * 256.0).floor() as i64).clamp(clamp(0), clamp(12).max(clamp(0)));
        // MAG_FILTER up to level 0, MIN_FILTER beyond.
        let filter = if lod <= 0 { self.0[1] & 7 } else { self.0[1] >> 4 & 3 };
        let last = (m.view.1 - m.view.0) as i64;
        let at = |l: i64| self.one_level(gpu, m, l.clamp(0, last) as u32, u, layer, filter);
        match self.0[1] >> 6 & 3 {
            1 => at(0),
            2 => at((lod + 127) >> 8),
            3 => {
                let (l, part) = (lod.clamp(0, last * 256) >> 8, (lod.clamp(0, last * 256) & 255) as f32 / 256.0);
                if part == 0.0 { at(l) } else { mix(at(l), at(l + 1), part) }
            }
            f => panic!("MIP_FILTER {f}"),
        }
    }

    fn one_level(&self, gpu: &Gpu, m: &Image, level: u32, u: [f32; 3], layer: i64, filter: u32) -> [u32; 4] {
        let p = self.position(m, level, u);
        if filter == 1 {
            return self.fetch(gpu, m, level, (p.map(|v| v >> 8), layer));
        }
        assert_eq!(filter, 2, "filter");
        let n = sides(m.dim);
        let t: [i64; 3] = core::array::from_fn(|k| if k < n { p[k] - 128 } else { 0 });
        let mut row: Vec<[u32; 4]> = (0..1i64 << n)
            .map(|c| self.fetch(gpu, m, level, (core::array::from_fn(|k| (t[k] >> 8) + (c >> k & 1)), layer)))
            .collect();
        for v in &t[..n] {
            row = row.chunks(2).map(|c| mix(c[0], c[1], (v & 255) as f32 / 256.0)).collect();
        }
        row[0]
    }

    pub fn gather(&self, gpu: &Gpu, m: &Image, u: [f32; 3], layer: i64, c: usize) -> [u32; 4] {
        let [x, y, _] = self.position(m, 0, u);
        let (i, j) = ((x - 128) >> 8, (y - 128) >> 8);
        [(i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j)].map(|(x, y)| self.fetch(gpu, m, 0, ([x, y, 0], layer))[c])
    }
}

/// `p + (q - p) * t` of four float channels, kept apart when a neighbour has no weight.
fn mix(p: [u32; 4], q: [u32; 4], t: f32) -> [u32; 4] {
    core::array::from_fn(|c| {
        let (p, q) = (f32::from_bits(p[c]), f32::from_bits(q[c]));
        (p * (1.0 - t) + q * t).to_bits()
    })
}

/// Where a byte of a row is within its GOB. TuringColor2D: sixteen-byte pieces, two across
/// and four down, then the same below them, then the right half.
pub fn in_gob(x: u64, y: u64) -> u64 {
    let piece = [[0u64, 0x10, 0x20, 0x30, 0x80, 0x90, 0xa0, 0xb0], [0x40, 0x50, 0x60, 0x70, 0xc0, 0xd0, 0xe0, 0xf0]];
    x % 64 / 32 * 256 + piece[(x % 32 / 16) as usize][(y % 8) as usize] + x % 16
}

/// Coordinates a filter runs over.
fn sides(dim: u32) -> usize {
    match dim & 3 {
        D1 => 1,
        D3 => 3,
        _ => 2,
    }
}

/// Whether a TEX takes its level from the pixel's neighbours (alone, or with a bias).
pub fn wants_neighbours(opc: u32, mode: u32) -> bool {
    opc == 0xb60 && mode & 1 == 0
}

/// The place a TEX samples in its image or cube face, for its neighbours' level.
pub fn place(dim: u32, first: u32, reg: &dyn Fn(u32) -> u32) -> [f32; 3] {
    let coords = if dim & 3 == D1 { 1 } else if dim & 3 >= D3 { 3 } else { 2 };
    let skip = (dim >= D1_ARRAY) as u32;
    let u: [f32; 3] = core::array::from_fn(|k| if k < coords { f32::from_bits(reg(first + skip + k as u32)) } else { 0.0 });
    if dim & 3 == CUBE {
        let (_, s, t) = face(u);
        return [s, t, 0.0];
    }
    u
}

/// The level at which neighbouring pixels are one texel apart.
pub fn level_of(gpu: &Gpu, handle: u32, slopes: [[f32; 3]; 2]) -> f32 {
    let n = Image::load(gpu, handle).size_at(0);
    let long = |d: [f32; 3]| (0..3).map(|k| (d[k] * n[k] as f32).powi(2)).sum::<f32>().sqrt();
    long(slopes[0]).max(long(slopes[1])).log2()
}

/// One TEX, TLD, TLD4 or TXD: `opc`, its instruction fields `f(low, bits)`, and the
/// registers. `near` is the level the neighbours give, for a TEX that wants it.
pub fn unit(gpu: &Gpu, opc: u32, handle: u32, near: f32, f: &dyn Fn(u32, u32) -> u32, reg: &dyn Fn(u32) -> u32) -> [u32; 4] {
    let m = Image::load(gpu, handle);
    let (dim, scalar, offsets) = (f(61, 3), f(60, 1) == 1, f(76, 1) == 1);
    assert_eq!(dim, m.dim, "the instruction's shape and the header's");
    let (fetch, grad, gather) = (opc == 0xb66, opc == 0xb6c, opc == 0xb63);
    let coords = if dim & 3 == D1 { 1 } else if dim & 3 >= D3 { 3 } else { 2 };
    let array = dim >= D1_ARRAY;
    // LZ (1) or LL (3); TLD4 has its component there.
    let mode = f(87, 2);
    let implicit = wants_neighbours(opc, mode);
    assert!(gather || implicit || if grad { mode == 0 } else { mode & 1 == 1 }, "level mode");
    // LL's level, or LB's bias.
    let level = !gather && !grad && mode & 2 == 2;
    assert_eq!(f(77, 1) == 1, fetch && (level || array), ".CL");
    let place = coords + array as usize;
    let extra = level as usize + offsets as usize;
    let (na, nb) = if grad {
        assert!(!scalar && !offsets && coords < 3);
        (place, 2 * coords)
    } else {
        assert_eq!(scalar, place + extra <= 4, ".SCR");
        if scalar { ((place + extra).div_ceil(2), (place + extra) / 2) } else { (place, extra) }
    };
    let run = |first: u32, n: usize| -> Vec<u32> {
        assert!(n > 0 || first == 255, "an unused operand is RZ");
        assert!(n == 0 || first % n.next_power_of_two() as u32 == 0 && first != 255, "register run of {n} at R{first}");
        (0..n as u32).map(|k| reg(first + k)).collect()
    };
    let (a, b) = (run(f(24, 8), na), run(f(32, 8), nb));
    let v: Vec<u32> = if grad { a.clone() } else { a.iter().chain(&b).copied().collect() };
    // TXD has the layer after the coordinates, the others before them.
    let (layer, at) = match (array, grad) {
        (false, _) => (0, &v[..coords]),
        (true, true) => (v[coords], &v[..coords]),
        (true, false) => (v[0], &v[1..place]),
    };
    let mut layer = layer as i64;
    let lod = if level { v[place] } else { 0 };
    // Signed 4-bit offsets, or 6-bit ones in bytes for a gather.
    let shift: [i64; 3] = core::array::from_fn(|k| {
        let bits = if gather { 6 } else { 4 };
        let raw = if offsets && k < coords { v[place + extra - 1] >> (k as u32 * if gather { 8 } else { 4 }) } else { 0 };
        (((raw << (32 - bits)) as i32) >> (32 - bits)) as i64
    });
    if fetch {
        assert!(dim & 3 != CUBE, "TLD of a cube");
        let p = core::array::from_fn(|k| at.get(k).map_or(0, |&c| c as i32 as i64) + shift[k]);
        // .CL clamps the layer and level.
        let lod = (lod as i32).clamp(0, (m.view.1 - m.view.0) as i32) as u32;
        return m.texel(gpu, lod, (p, layer.min(m.layers - 1)));
    }
    let mut u: [f32; 3] = core::array::from_fn(|k| at.get(k).map_or(0.0, |&c| f32::from_bits(c)));
    if dim & 3 == CUBE {
        let (face, s, t) = face(u);
        layer = layer * 6 + face;
        u = [s, t, 0.0];
    }
    let s = Sampler::load(gpu, handle);
    let n = m.size_at(0);
    let u: [f32; 3] = core::array::from_fn(|k| if shift[k] == 0 { u[k] } else {
        // In texels of the level sampled.
        let l = if level { f32::from_bits(lod) as u32 } else { 0 };
        u[k] + shift[k] as f32 / m.size_at(l)[k] as f32
    });
    if gather {
        return s.gather(gpu, &m, u, layer, mode as usize);
    }
    let lod = if grad {
        // The longer of the two derivatives, in texels.
        let long = |d: usize| (0..coords).map(|k| (f32::from_bits(b[2 * k + d]) * n[k] as f32).powi(2)).sum::<f32>().sqrt();
        long(0).max(long(1)).log2()
    } else {
        f32::from_bits(lod) + near
    };
    s.sample(gpu, &m, u, layer, lod)
}

/// The face a direction meets and where, from 0 to 1 (Vulkan's cube map face table).
fn face([x, y, z]: [f32; 3]) -> (i64, f32, f32) {
    let long = x.abs().max(y.abs()).max(z.abs());
    assert_eq!(long, 1.0, "a direction scaled to its longest side");
    let (face, s, t) = if z.abs() == long {
        if z > 0.0 { (4, x, -y) } else { (5, -x, -y) }
    } else if y.abs() == long {
        if y > 0.0 { (2, x, z) } else { (3, x, -z) }
    } else if x > 0.0 {
        (0, -z, -y)
    } else {
        (1, z, -y)
    };
    (face, (s + 1.0) * 0.5, (t + 1.0) * 0.5)
}

/// The texel a SULD or SUST names: its shape field, the image and the address registers.
pub fn surface(m: &Image, shape: u32, first: u32, reg: &dyn Fn(u32) -> u32) -> At {
    // 1D, 1D_ARRAY, 2D, 2D_ARRAY, 3D.
    let (dim, words) = match shape {
        0 => (D1, 1),
        2 => (D1_ARRAY, 2),
        3 => (1, 2),
        4 => (5, 3u32),
        5 => (D3, 3),
        s => panic!("surface shape {s}"),
    };
    assert_eq!(dim, m.dim(), "the instruction's shape and the header's");
    assert!(first % words.next_power_of_two() == 0 && first != 255, "register run");
    let v: Vec<i64> = (0..words).map(|k| reg(first + k) as i32 as i64).collect();
    match shape {
        0 => ([v[0], 0, 0], 0),
        2 => ([v[0], 0, 0], v[1]),
        3 => ([v[0], v[1], 0], 0),
        4 => ([v[0], v[1], 0], v[2]),
        _ => ([v[0], v[1], v[2]], 0),
    }
}
