// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Tiled textures through the compute API, checked by the simulator test and by
//! bobbinsuite on the RTX: one shader samples every shape and level, another stores into
//! storage images of every shape and loads them back, and the CPU reads what it stored.
//! Three more do atomics on storage images, take gradients and run-time offsets, and
//! read packed and compressed formats.

use alloc::vec;
use alloc::vec::Vec;

use sex_bobbin::sm86::TexDim;

use crate::device::{Bound, Device, Error, Image, Queue, SamplerSlot};
use crate::image::{Address, Format, Num, Pack, Sampler};
use crate::texels;
use crate::tiled::{Shape, View};

/// One wrong word: which part of the check, the thread and word in it, and the values
/// (floats' bits in the sampled part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Miss {
    /// `sampled` and `loaded`: the shader's vector. `stored`: the image.
    pub part: &'static str,
    pub vector: u32,
    /// The thread; for `stored`, the level and layer (`level << 16 | layer`); for
    /// `format`, whose vector is the VkFormat, the level and channel.
    pub at: u32,
    /// The channel; for `stored` and `format`, the texel in the level.
    pub word: u32,
    pub got: u32,
    pub want: u32,
}

/// Wrong words, by part.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wrong {
    /// Bit `n`: some thread's vector `n` was wrong (see `texture_shapes.comp`).
    pub sampled_mask: u32,
    pub sampled: usize,
    pub loaded: usize,
    /// Texels in memory, seen from the CPU.
    pub stored: usize,
    /// Old values, results and tickets of the atomics.
    pub atomics: usize,
    pub gradients: usize,
    /// Channels of packed and compressed texels further off than the hardware may be.
    pub formats: usize,
    /// The most a channel of formats with blended or converted values was off by.
    pub blending: f32,
    /// Words of 3D filtering that were off by no more than the hardware's rounding of
    /// its weights (see `filter_slack`), and the most any was off by.
    pub rounded: usize,
    pub rounding: f32,
    /// The first wrong word of each vector or image.
    pub misses: Vec<Miss>,
}

impl Wrong {
    pub fn none(&self) -> bool {
        self.sampled + self.loaded + self.stored + self.atomics + self.gradients + self.formats == 0
    }

    fn miss(&mut self, m: Miss) {
        if !self.misses.iter().any(|o| (o.part, o.vector) == (m.part, m.vector)) {
            self.misses.push(m);
        }
    }
}

pub fn run<Q: Queue>(dev: &mut Device<Q>) -> Result<Wrong, Error> {
    let mut wrong = Wrong::default();
    sample(dev, &mut wrong)?;
    store(dev, &mut wrong)?;
    gradients(dev, &mut wrong)?;
    formats(dev, &mut wrong)?;
    Ok(wrong)
}

/// Atomics on images of every shape.
pub fn run_atomics<Q: Queue>(dev: &mut Device<Q>) -> Result<Wrong, Error> {
    let mut wrong = Wrong::default();
    atomics(dev, &mut wrong)?;
    Ok(wrong)
}

fn format(vk: u32) -> Result<Format, Error> {
    Format::from_vk(vk).ok_or(Error::Bindings)
}

fn shape(dim: TexDim, [width, height, depth]: [u32; 3], layers: u32, levels: u32, vk: u32) -> Result<Shape, Error> {
    Ok(Shape { dim, width, height, depth, layers, levels, format: format(vk)? })
}

/// The sampled textures' texel (x, y, z) of a level and layer. Small whole numbers, so
/// every filtered value is exact.
fn texel(level: u32, layer: u32, [x, y, z]: [i32; 3]) -> [f32; 4] {
    let (l, n) = (level as i32, layer as i32);
    [(x + 128 * y) as f32, (z * 16 + n + 1) as f32, (l * 8 + (x ^ y)) as f32, ((x * 7 + y * 3 + z * 5 + n * 11) % 64) as f32]
}

fn size(s: &Shape, level: u32) -> [i32; 3] {
    [s.width, s.height, s.depth].map(|n| (n >> level).max(1) as i32)
}

/// One texture under a repeating sampler.
struct Tex(Shape);

impl Tex {
    fn at(&self, level: u32, layer: u32, p: [i32; 3]) -> [f32; 4] {
        let n = size(&self.0, level);
        let mut v = texel(level, layer, core::array::from_fn(|k| p[k].rem_euclid(n[k])));
        // Missing channels read 0, 0, 1.
        let have = self.0.format.channels as usize;
        for (c, v) in v.iter_mut().enumerate().skip(have) {
            *v = if c == 3 { 1.0 } else { 0.0 };
        }
        v
    }

    /// Linear filter at `p`, in 64ths of a texel.
    fn linear(&self, level: u32, layer: u32, p: [i32; 3]) -> [f32; 4] {
        let sides = if self.0.dim.cube() { 2 } else { self.0.dim.coords() as usize };
        let mut sum = [0f64; 4];
        for corner in 0..1usize << sides {
            let mut weight = 1f64;
            let q = core::array::from_fn(|k| {
                if k >= sides {
                    return 0;
                }
                let t = p[k] - 32;
                let (part, high) = (t.rem_euclid(64) as f64 / 64.0, corner >> k & 1 == 1);
                weight *= if high { part } else { 1.0 - part };
                t.div_euclid(64) + high as i32
            });
            for (s, v) in sum.iter_mut().zip(self.at(level, layer, q)) {
                *s += weight * f64::from(v);
            }
        }
        sum.map(|s| s as f32)
    }

    /// How far a filtered value may be from the exact one: positions and weights are only
    /// kept to 1/256 of a texel (`subTexelPrecisionBits`), so half of that on each of
    /// three axes and between two levels, times the texels' spread.
    fn filter_slack(&self, level: u32, p: [i32; 3]) -> [f32; 4] {
        let (mut low, mut high) = ([f32::MAX; 4], [f32::MIN; 4]);
        for corner in 0..8 {
            let v = self.at(level, 0, core::array::from_fn(|k| (p[k] - 32).div_euclid(64) + (corner >> k & 1)));
            for c in 0..4 {
                (low[c], high[c]) = (low[c].min(v[c]), high[c].max(v[c]));
            }
        }
        core::array::from_fn(|c| (high[c] - low[c]) * 4.0 / 512.0)
    }

    /// A gather's four texels around the corner after texel (x, y), of one channel.
    fn gather(&self, layer: u32, [x, y]: [i32; 2], c: usize) -> [f32; 4] {
        [[x, y + 1, 0], [x + 1, y + 1, 0], [x + 1, y, 0], [x, y, 0]].map(|p| self.at(0, layer, p)[c])
    }
}

/// Every texel of the texture, written from the CPU.
fn fill<Q: Queue>(dev: &mut Device<Q>, s: &Shape) -> Result<Image, Error> {
    let image = dev.create_texture(*s)?;
    for level in 0..s.levels {
        let [w, h, d] = size(s, level);
        for layer in 0..s.layers {
            let mut bytes = Vec::new();
            for i in 0..w * h * d {
                let t = texel(level, layer, [i % w, i / w % h, i / (w * h)]);
                bytes.extend(t[..s.format.channels as usize].iter().flat_map(|v| v.to_le_bytes()));
            }
            dev.write_level(&image, level, layer, &bytes)?;
        }
    }
    Ok(image)
}

const VECTORS: usize = 20;
const SAMPLE_GROUPS: u32 = 8;

fn sample<Q: Queue>(dev: &mut Device<Q>, wrong: &mut Wrong) -> Result<(), Error> {
    let shapes = [
        shape(TexDim::D1, [32, 1, 1], 1, 6, 100)?,
        shape(TexDim::D1Array, [16, 1, 1], 3, 2, 103)?,
        shape(TexDim::D2, [64, 128, 1], 1, 8, 109)?,
        shape(TexDim::D2Array, [32, 16, 1], 5, 3, 109)?,
        shape(TexDim::D3, [32, 16, 8], 1, 4, 109)?,
        shape(TexDim::Cube, [16, 16, 1], 6, 5, 109)?,
        shape(TexDim::CubeArray, [8, 8, 1], 12, 2, 109)?,
    ];
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::texture_shapes())?;
    let mut images = Vec::new();
    for s in &shapes {
        images.push(fill(dev, s)?);
    }
    let wrap = Sampler { linear: true, address: [Address::Repeat; 3], ..Sampler::NEAREST };
    let smooth = dev.create_sampler(&wrap)?;
    let blend = dev.create_sampler(&Sampler { mip_linear: true, ..wrap })?;
    let nearest = dev.create_sampler(&Sampler::NEAREST)?;
    let with: [&SamplerSlot; 7] = [&smooth, &smooth, &smooth, &smooth, &blend, &nearest, &nearest];
    let threads = 64 * SAMPLE_GROUPS as usize;
    let out = dev.create_buffer((threads * VECTORS * 16) as u64)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(images.iter().zip(with).map(|(i, s)| Bound::Combined(i, s)));
    let mut c = dev.commands();
    c.dispatch_bound(dev, &pipeline, &[&set], &[], [SAMPLE_GROUPS, 1, 1])?;
    dev.submit(c)?;

    let mut got = vec![0u32; threads * VECTORS * 4];
    dev.read(&out, 0, &mut got)?;
    for (i, got) in got.chunks(VECTORS * 4).enumerate() {
        let (want, slack) = sampled(&shapes, i as i32);
        for (k, (&got, want)) in got.iter().zip(want.iter().flatten()).enumerate() {
            if got == want.to_bits() {
                continue;
            }
            let (n, word) = (k / 4, k % 4);
            let off = (f32::from_bits(got) - want).abs();
            if (11..13).contains(&n) && off <= slack[n - 11][word] {
                wrong.rounded += 1;
                wrong.rounding = wrong.rounding.max(off);
                continue;
            }
            wrong.sampled += 1;
            wrong.sampled_mask |= 1 << n;
            wrong.miss(Miss { part: "sampled", vector: n as u32, at: i as u32, word: word as u32, got, want: want.to_bits() });
        }
    }
    for i in images {
        dev.destroy_image(i)?;
    }
    for s in [smooth, blend, nearest] {
        dev.destroy_sampler(s);
    }
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)
}

/// What thread `i` of `texture_shapes.comp` must read, and how far off vectors 11 and 12
/// (3D filtering, whose weights are products of three) may be.
fn sampled(shapes: &[Shape; 7], i: i32) -> ([[f32; 4]; VECTORS], [[f32; 4]; 2]) {
    let [line, lines, plane, planes, solid, cube, cubes] = shapes.map(Tex);
    let r = (i as u32).wrapping_mul(2654435769);
    let [x, y, z] = [r >> 24, r >> 16 & 255, r >> 8 & 255].map(|v| v as i32);
    let m = i % 7;
    let level = m as u32;
    // Eighths of a texel, in 64ths.
    let p = [x, y, z].map(|v| v * 8);
    let (three, five, face) = ((z % 3) as u32, (z % 5) as u32, (z % 6) as u32);
    let l3 = level & 3;
    let mut slack = [solid.filter_slack(l3, p), [0.0; 4]];
    let blend = {
        let near = l3.min(2);
        let place = |k: u32| p.map(|v| (v << l3) >> k);
        let (a, b) = (solid.linear(near, 0, place(near)), solid.linear(near + 1, 0, place(near + 1)));
        let (e, f) = (solid.filter_slack(near, place(near)), solid.filter_slack(near + 1, place(near + 1)));
        // The levels' own errors, then the blend's: its weight has 1/256 steps too.
        slack[1] = core::array::from_fn(|c| e[c].max(f[c]) + (a[c] - b[c]).abs() / 128.0);
        core::array::from_fn(|c| (a[c] + b[c]) * 0.5)
    };
    let l5 = level % 5;
    let want = [
        line.linear(0, 0, p),
        line.at(level % 6, 0, [x & (31 >> (m % 6)), 0, 0]),
        lines.linear(0, three, p),
        lines.at(1, three, [x & 7, 0, 0]),
        plane.linear(level, 0, p),
        plane.at(level, 0, [x & (63 >> m), y & (127 >> m), 0]),
        plane.linear(level, 0, p),
        planes.linear(0, five, p),
        planes.linear(1, five, [p[0] - 3 * 64, p[1] + 2 * 64, 0]),
        planes.at(2, five, [2 + (x & 3), y & 1, 0]),
        planes.gather(five, [(p[0] + 4 - 32).div_euclid(64) + 5, (p[1] + 4 - 32).div_euclid(64) - 6], 2),
        solid.linear(l3, 0, p),
        blend,
        solid.at(l3, 0, [x & (31 >> l3), y & (15 >> l3), z & (7 >> l3)]),
        cube.at(l5, face, [x & (15 >> l5), y & (15 >> l5), 0]),
        cubes.at(1, face + 6 * (i as u32 & 1), [x & 3, y & 3, 0]),
        cube.gather(face, [x % 15, y % 15], 0),
        [16.0, 8.0, 5.0, 8.0],
        [8.0, 8.0, 2.0, 8.0],
        [16.0, 8.0, 4.0, 3.0],
    ];
    (want, slack)
}

const LOADS: usize = 6;
const STORE_GROUPS: u32 = 64;

/// A storage image's shape, the level and layers the shader sees, and what it stores.
struct Stored {
    shape: Shape,
    level: u32,
    dim: TexDim,
    value: fn([u32; 3]) -> [u32; 4],
}

fn store<Q: Queue>(dev: &mut Device<Q>, wrong: &mut Wrong) -> Result<(), Error> {
    let one = |shape, dim, value| Stored { shape, level: 0, dim, value };
    let all = [
        Stored { level: 1, ..one(shape(TexDim::D3, [20, 12, 9], 1, 3, 41)?, TexDim::D3, |[x, y, z]| [x, y, z, 200]) },
        one(shape(TexDim::D2Array, [37, 21, 1], 5, 1, 98)?, TexDim::D2Array, |[x, y, z]| [x + 1000 * y + 1_000_000 * z, 0, 0, 1]),
        one(shape(TexDim::D1, [300, 1, 1], 1, 1, 74)?, TexDim::D1, |[x, _, _]| [x * 3 + 7, 0, 0, 1]),
        one(shape(TexDim::D1Array, [24, 1, 1], 3, 1, 101)?, TexDim::D1Array, |[x, _, z]| [x, z, 0, 1]),
        one(shape(TexDim::Cube, [8, 8, 1], 6, 2, 95)?, TexDim::D2Array, |[x, y, z]| [x, y, z, 40000]),
        Stored { level: 1, ..one(shape(TexDim::CubeArray, [8, 8, 1], 12, 2, 98)?, TexDim::D2Array, |[x, y, z]| [x + 16 * y + 256 * z, 0, 0, 1]) },
    ];
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::texture_store())?;
    let mut images = Vec::new();
    let mut views = Vec::new();
    for s in &all {
        let image = dev.create_texture(s.shape)?;
        let view = View { dim: s.dim, first_level: s.level, levels: 1, first_layer: 0, layers: s.shape.layers };
        views.push(dev.create_view(&image, &view)?);
        images.push(image);
    }
    let threads = 64 * STORE_GROUPS as usize;
    let out = dev.create_buffer((threads * LOADS * 16) as u64)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(views.iter().map(Bound::Image));
    let mut c = dev.commands();
    for pass in 0..2 {
        c.dispatch_bound(dev, &pipeline, &[&set], &[pass], [STORE_GROUPS, 1, 1])?;
    }
    dev.submit(c)?;

    let mut got = vec![0u32; threads * LOADS * 4];
    dev.read(&out, 0, &mut got)?;
    for (i, got) in got.chunks(LOADS * 4).enumerate() {
        let [solid, planes, line, lines, cube, cubes] = core::array::from_fn(|n| {
            let s: &Stored = &all[n];
            let ([w, h, d], i) = (size(&s.shape, s.level).map(|v| v as u32), i as u32);
            (s.value)([i % w, i / w % h, i / (w * h) % (d * s.shape.layers)])
        });
        let want = [solid, [planes[0], line[0], lines[0], lines[1]], cube, [cubes[0], 4, 4, 2], [10, 6, 4, 8], [37, 21, 5, 3]];
        for (k, (&got, &want)) in got.iter().zip(want.iter().flatten()).enumerate() {
            if got != want {
                wrong.loaded += 1;
                wrong.miss(Miss { part: "loaded", vector: k as u32 / 4, at: i as u32, word: k as u32 % 4, got, want });
            }
        }
    }
    for (n, (s, image)) in all.iter().zip(&images).enumerate() {
        for level in 0..s.shape.levels {
            for layer in 0..s.shape.layers {
                stored(dev, s, image, n as u32, level, layer, wrong)?;
            }
        }
    }
    for i in views.into_iter().chain(images) {
        dev.destroy_image(i)?;
    }
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)
}

/// Counts channels in memory that are not what the shader stored, or 0 on a level it did
/// not see.
fn stored<Q: Queue>(dev: &mut Device<Q>, s: &Stored, image: &Image, n: u32, level: u32, layer: u32, wrong: &mut Wrong) -> Result<(), Error> {
    let [w, h, d] = size(&s.shape, level).map(|v| v as u32);
    let f = s.shape.format;
    let mut bytes = vec![0u8; (w * h * d * f.block_bytes()) as usize];
    dev.read_level(image, level, layer, &mut bytes)?;
    for (i, texel) in bytes.chunks(f.block_bytes() as usize).enumerate() {
        let i = i as u32;
        let want = if level == s.level { (s.value)([i % w, i / w % h, i / (w * h) + layer]) } else { [0; 4] };
        for (got, want) in texel.chunks((f.bits / 8) as usize).zip(want) {
            if got != &want.to_le_bytes()[..got.len()] {
                wrong.stored += 1;
                let mut word = [0; 4];
                word[..got.len()].copy_from_slice(got);
                wrong.miss(Miss { part: "stored", vector: n, at: level << 16 | layer, word: i, got: u32::from_le_bytes(word), want });
            }
        }
    }
    Ok(())
}

const ATOMIC_WORDS: usize = 12;
const ATOMIC_GROUPS: u32 = 32;

fn atomics<Q: Queue>(dev: &mut Device<Q>, wrong: &mut Wrong) -> Result<(), Error> {
    let shapes = [
        shape(TexDim::D2, [16, 8, 1], 1, 1, 98)?,
        shape(TexDim::D3, [4, 4, 4], 1, 1, 99)?,
        shape(TexDim::D2Array, [32, 32, 1], 2, 1, 98)?,
        shape(TexDim::D1, [8, 1, 1], 1, 1, 98)?,
        shape(TexDim::Cube, [4, 4, 1], 6, 1, 98)?,
        shape(TexDim::D1Array, [8, 1, 1], 2, 1, 98)?,
    ];
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::texture_atomics())?;
    let mut images = Vec::new();
    let mut views = Vec::new();
    for s in &shapes {
        let image = dev.create_texture(*s)?;
        let dim = if s.dim.cube() { TexDim::D2Array } else { s.dim };
        views.push(dev.create_view(&image, &View { dim, ..s.whole() })?);
        images.push(image);
    }
    // Texels of `line` that min and and work down from.
    let mut line = [0u32; 8];
    (line[3], line[5]) = (u32::MAX, u32::MAX);
    let bytes: Vec<u8> = line.iter().flat_map(|w| w.to_le_bytes()).collect();
    dev.write_level(&images[3], 0, 0, &bytes)?;
    let threads = 64 * ATOMIC_GROUPS;
    let out = dev.create_buffer((threads as usize * ATOMIC_WORDS * 4) as u64)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(views.iter().map(Bound::Image));
    let mut c = dev.commands();
    for pass in 0..2 {
        c.dispatch_bound(dev, &pipeline, &[&set], &[pass], [ATOMIC_GROUPS, 1, 1])?;
    }
    dev.submit(c)?;

    // The same on the CPU, one thread after another.
    let mut want: Vec<Vec<u32>> = shapes.iter().map(|s| vec![0u32; (s.width * s.height * s.depth * s.layers) as usize]).collect();
    want[3].copy_from_slice(&line);
    for i in 0..threads {
        let n = i as usize;
        let mut on = |image: usize, at: usize, f: &dyn Fn(u32) -> u32| {
            let t = &mut want[image][at];
            *t = f(*t);
        };
        on(0, n & 127, &|t| t.wrapping_add(i));
        if i & 64 == 0 {
            on(1, n & 63, &|t| (t as i32).min(-(i as i32)) as u32);
        } else {
            on(1, (n & 63) ^ 0x15, &|t| (t as i32).max(i as i32) as u32);
        }
        on(3, 0, &|t| t + 1);
        on(3, 1, &|t| t | 1 << (i & 31));
        on(3, 2, &|t| t ^ i.wrapping_mul(2654435769));
        on(3, 3, &|t| t & !(1 << (i & 15)));
        on(3, 4, &|t| t.max(i ^ 5));
        on(3, 5, &|t| t.min(i + 100));
        on(4, (n & 15) + 16 * (n % 6), &|t| t + i);
        on(5, (n & 7) + 8 * (n >> 3 & 1), &|t| t + 3);
    }
    let mut got = vec![0u32; threads as usize * ATOMIC_WORDS];
    dev.read(&out, 0, &mut got)?;
    for (i, got) in got.chunks(ATOMIC_WORDS).enumerate() {
        let n = i as u32;
        // Old values: exchange, add, compare and swap (it matches), again (it does not),
        // max, min, and, or, xor.
        let mut o = [0u32; ATOMIC_WORDS];
        (o[1], o[2], o[3], o[4]) = (n + 1, n + 11, n * 3, n * 3);
        o[5] = o[4].max(5000);
        o[6] = o[5].min(6000);
        o[7] = o[6] & 0xff0;
        o[8] = o[7] | n << 16;
        o[9] = o[8] ^ 0xffff;
        o[10] = want[1][i & 63];
        o[11] = 1;
        want[2][i] = o[9];
        for (k, (&got, want)) in got.iter().zip(o).enumerate() {
            if got != want {
                wrong.atomics += 1;
                wrong.miss(Miss { part: "atomic", vector: k as u32, at: n, word: 0, got, want });
            }
        }
    }
    for (n, (s, image)) in shapes.iter().zip(&images).enumerate() {
        let layer_texels = (s.width * s.height * s.depth) as usize;
        for (layer, want) in want[n].chunks(layer_texels).enumerate() {
            let mut bytes = vec![0u8; layer_texels * 4];
            dev.read_level(image, 0, layer as u32, &mut bytes)?;
            for (i, (got, &want)) in bytes.chunks(4).zip(want).enumerate() {
                let got = u32::from_le_bytes([got[0], got[1], got[2], got[3]]);
                if got != want {
                    wrong.atomics += 1;
                    wrong.miss(Miss { part: "atomic texel", vector: n as u32, at: layer as u32, word: i as u32, got, want });
                }
            }
        }
    }
    for i in views.into_iter().chain(images) {
        dev.destroy_image(i)?;
    }
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)
}

const GRADIENTS: usize = 6;

fn gradients<Q: Queue>(dev: &mut Device<Q>, wrong: &mut Wrong) -> Result<(), Error> {
    let shapes = [
        shape(TexDim::D2Array, [32, 16, 1], 5, 3, 109)?,
        shape(TexDim::D3, [32, 16, 8], 1, 4, 109)?,
        shape(TexDim::Cube, [16, 16, 1], 6, 5, 109)?,
        shape(TexDim::CubeArray, [8, 8, 1], 12, 2, 109)?,
    ];
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::texture_gradients())?;
    let mut images = Vec::new();
    for s in &shapes {
        images.push(fill(dev, s)?);
    }
    let sampler = dev.create_sampler(&Sampler { address: [Address::Repeat; 3], ..Sampler::NEAREST })?;
    let threads = 64 * SAMPLE_GROUPS as usize;
    let out = dev.create_buffer((threads * GRADIENTS * 16) as u64)?;
    let mut set = vec![Bound::Buffer(&out)];
    set.extend(images.iter().map(|i| Bound::Combined(i, &sampler)));
    let mut c = dev.commands();
    c.dispatch_bound(dev, &pipeline, &[&set], &[], [SAMPLE_GROUPS, 1, 1])?;
    dev.submit(c)?;

    let mut got = vec![0u32; threads * GRADIENTS * 4];
    dev.read(&out, 0, &mut got)?;
    let [planes, solid, cube, cubes] = shapes.map(Tex);
    for (i, got) in got.chunks(GRADIENTS * 4).enumerate() {
        let r = (i as u32).wrapping_mul(2654435769);
        let [x, y, z] = [r >> 24, r >> 16 & 255, r >> 8 & 255].map(|v| v as i32);
        let (n, l, l5, l1) = (i as i32, i as u32 & 3, i as u32 % 5, i as u32 & 1);
        let (layer, face) = (z as u32 % 5, z as u32 % 6);
        let corner = |by: [i32; 2], c: usize| planes.gather(layer, [(x & 31) + by[0], (y & 15) + by[1]], c);
        let want = [
            solid.at(l, 0, [x & (31 >> l), y & (15 >> l), z & (7 >> l)]),
            cube.at(l5, face, [x & (15 >> l5), y & (15 >> l5), 0]),
            cubes.at(l1, face + 6 * (i as u32 >> 1 & 1), [x & (7 >> l1), y & (7 >> l1), 0]),
            planes.at(1, layer, [(x & 15) - 3, (y & 7) + 7, 0]),
            corner([(n & 63) - 32, 31 - (n >> 3 & 63)], 0),
            // The last of a gather is the texel at the corner's own place.
            [[0, 0], [-8, 7], [5, -3], [1, 2]].map(|by| corner(by, 3)[3]),
        ];
        for (k, (&got, want)) in got.iter().zip(want.iter().flatten()).enumerate() {
            if got != want.to_bits() {
                wrong.gradients += 1;
                wrong.miss(Miss { part: "gradient", vector: k as u32 / 4, at: i as u32, word: k as u32 % 4, got, want: want.to_bits() });
            }
        }
    }
    for i in images {
        dev.destroy_image(i)?;
    }
    dev.destroy_sampler(sampler);
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)
}

/// `VkFormat` numbers: the packed ones, then BC1 to BC7 with and without alpha, sign and
/// sRGB.
const FORMATS: [u32; 15] = [64, 122, 123, 131, 133, 134, 135, 137, 139, 140, 141, 142, 143, 144, 145];

fn formats<Q: Queue>(dev: &mut Device<Q>, wrong: &mut Wrong) -> Result<(), Error> {
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::texture_formats())?;
    let sampler = dev.create_sampler(&Sampler::NEAREST)?;
    for vk in FORMATS {
        // Sides that are not whole blocks in the smaller levels.
        let s = shape(TexDim::D2Array, [20, 12, 1], 2, 3, vk)?;
        let f = s.format;
        let image = dev.create_texture(s)?;
        let (side, bytes) = (f.block_side(), f.block_bytes() as usize);
        let mut seed = vk;
        let mut firsts = Vec::new();
        let mut want = Vec::new();
        for level in 0..s.levels {
            let [w, h, _] = size(&s, level).map(|n| n as u32);
            let (across, down) = (w.div_ceil(side), h.div_ceil(side));
            firsts.push(want.len() as u32 / 4);
            for layer in 0..s.layers {
                let mut blocks = vec![0u8; (across * down) as usize * bytes];
                for b in blocks.chunks_mut(4) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    b.copy_from_slice(&(seed ^ seed >> 15).to_le_bytes());
                }
                for b in blocks.chunks_mut(bytes) {
                    // The modes the reference knows, and no float beyond the largest.
                    match f.pack {
                        Pack::Bc7 => b[0] = b[0] & 0x80 | 0x40,
                        Pack::Bc6 { .. } => b[0] = b[0] & 0xe0 | 3,
                        Pack::Rg11b10 => (b[1], b[2], b[3]) = (b[1] & 0xfb, b[2] & 0xdf, b[3] & 0x7f),
                        _ => {}
                    }
                }
                dev.write_level(&image, level, layer, &blocks)?;
                for i in 0..w * h {
                    let (x, y) = (i % w, i / w);
                    let b = &blocks[((y / side * across + x / side) as usize) * bytes..][..bytes];
                    let mut t = if side == 1 {
                        texels::packed(f.pack, f.num, u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or(Error::Bindings)?
                    } else {
                        texels::block(f.pack, f.num, b).ok_or(Error::Bindings)?[(y % 4 * 4 + x % 4) as usize]
                    };
                    if f.channels == 3 {
                        t[3] = 1.0;
                    }
                    want.extend(t);
                }
            }
        }
        let count = want.len() / 4;
        let out = dev.create_buffer((count.next_multiple_of(64) + 64) as u64 * 16)?;
        let set = [Bound::Buffer(&out), Bound::Combined(&image, &sampler)];
        let mut c = dev.commands();
        // In this order: a level's spare threads write where the next level's texels go.
        for (level, &first) in firsts.iter().enumerate() {
            let end = firsts.get(level + 1).copied().unwrap_or(count as u32);
            c.dispatch_bound(dev, &pipeline, &[&set], &[level as u32, first], [(end - first).div_ceil(64), 1, 1])?;
        }
        dev.submit(c)?;
        let mut got = vec![0u32; count * 4];
        dev.read(&out, 0, &mut got)?;
        // The RTX blends a block's ends with short weights, not exact thirds, fifths and
        // sevenths. Measured on the x17: BC1-3 green takes about 80/256 for a third (up to
        // 5.8 steps of eight bits off), BC4 and BC5 take 64ths (12, 24, 40 and 52 for
        // fifths, up to 3.4 steps, twice that over the signed range). BC6H, BC7 and the
        // packed formats are exact.
        let steps = match (f.pack, f.num, f.srgb) {
            (Pack::Rg11b10 | Pack::Rgb9e5 | Pack::Bc6 { .. }, ..) => 0.0,
            (Pack::Rgb10a2 | Pack::Bc7, _, false) => 0.0003,
            (Pack::Bc7, _, true) => 6.0,
            (Pack::Bc4 | Pack::Bc5, Num::Snorm, _) => 7.0,
            (Pack::Bc4 | Pack::Bc5, ..) => 3.5,
            (_, _, false) => 6.0,
            // The curve is up to 2.3 times as steep.
            (_, _, true) => 14.0,
        };
        let slack = steps / 255.0;
        for (k, (&got, &want)) in got.iter().zip(&want).enumerate() {
            let want = if f.srgb && k % 4 != 3 { linear(want) } else { want };
            let off = (f32::from_bits(got) - want).abs();
            // Also counts what is not a number.
            if !(off <= slack) {
                wrong.formats += 1;
                let texel = k as u32 / 4;
                let level = firsts.iter().rposition(|&f| f <= texel).unwrap_or(0);
                wrong.miss(Miss { part: "format", vector: vk, at: (level as u32) << 16 | k as u32 % 4, word: texel - firsts[level], got, want: want.to_bits() });
            } else {
                wrong.blending = wrong.blending.max(off);
            }
        }
        dev.destroy_buffer(out)?;
        dev.destroy_image(image)?;
    }
    dev.destroy_sampler(sampler);
    dev.destroy_pipeline(pipeline)
}

/// sRGB decoding, to about 1e-4: x^2.4 = x^2 * x^0.4, and x^0.4 by Newton's method on
/// y^5 = x^2 (there is no `powf` without std).
fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        return v / 12.92;
    }
    let x = (v + 0.055) / 1.055;
    let mut y = 1.0f32;
    for _ in 0..12 {
        y -= (y * y * y * y * y - x * x) / (5.0 * y * y * y * y);
    }
    x * x * y
}
