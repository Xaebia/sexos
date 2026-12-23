// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Tiled textures through the compute API, checked by the simulator test and by
//! bobbinsuite on the RTX: one shader samples every shape and level, another stores into
//! storage images of every shape and loads them back, and the CPU reads what it stored.

use alloc::vec;
use alloc::vec::Vec;

use sex_bobbin::sm86::TexDim;

use crate::device::{Bound, Device, Error, Image, Queue, SamplerSlot};
use crate::image::{Address, Format, Sampler};
use crate::tiled::{Shape, View};

/// Wrong words, by part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wrong {
    /// Bit `n`: some thread's vector `n` was wrong (see `texture_shapes.comp`).
    pub sampled_mask: u32,
    pub sampled: usize,
    pub loaded: usize,
    /// Texels in memory, seen from the CPU.
    pub stored: usize,
}

impl Wrong {
    pub fn none(&self) -> bool {
        *self == Wrong::default()
    }
}

pub fn run<Q: Queue>(dev: &mut Device<Q>) -> Result<Wrong, Error> {
    let mut wrong = Wrong::default();
    sample(dev, &mut wrong)?;
    store(dev, &mut wrong)?;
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
        for (n, (got, want)) in got.chunks(4).zip(sampled(&shapes, i as i32)).enumerate() {
            let bad = got.iter().zip(want).filter(|(g, w)| **g != w.to_bits()).count();
            if bad > 0 {
                wrong.sampled += bad;
                wrong.sampled_mask |= 1 << n;
            }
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

/// What thread `i` of `texture_shapes.comp` must read.
fn sampled(shapes: &[Shape; 7], i: i32) -> [[f32; 4]; VECTORS] {
    let [line, lines, plane, planes, solid, cube, cubes] = shapes.map(Tex);
    let r = (i as u32).wrapping_mul(2654435769);
    let [x, y, z] = [r >> 24, r >> 16 & 255, r >> 8 & 255].map(|v| v as i32);
    let m = i % 7;
    let level = m as u32;
    // Eighths of a texel, in 64ths.
    let p = [x, y, z].map(|v| v * 8);
    let (three, five, face) = ((z % 3) as u32, (z % 5) as u32, (z % 6) as u32);
    let l3 = level & 3;
    let blend = {
        let near = l3.min(2);
        let place = |k: u32| p.map(|v| (v << l3) >> k);
        let (a, b) = (solid.linear(near, 0, place(near)), solid.linear(near + 1, 0, place(near + 1)));
        core::array::from_fn(|c| (a[c] + b[c]) * 0.5)
    };
    let l5 = level % 5;
    [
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
    ]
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
        wrong.loaded += got.iter().zip(want.iter().flatten()).filter(|(g, w)| g != w).count();
    }
    for (s, image) in all.iter().zip(&images) {
        for level in 0..s.shape.levels {
            for layer in 0..s.shape.layers {
                wrong.stored += stored(dev, s, image, level, layer)?;
            }
        }
    }
    for i in views.into_iter().chain(images) {
        dev.destroy_image(i)?;
    }
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)
}

/// Channels in memory that are not what the shader stored, or 0 on a level it did not see.
fn stored<Q: Queue>(dev: &mut Device<Q>, s: &Stored, image: &Image, level: u32, layer: u32) -> Result<usize, Error> {
    let [w, h, d] = size(&s.shape, level).map(|v| v as u32);
    let f = s.shape.format;
    let mut bytes = vec![0u8; (w * h * d * f.texel_bytes()) as usize];
    dev.read_level(image, level, layer, &mut bytes)?;
    let mut bad = 0;
    for (i, texel) in bytes.chunks(f.texel_bytes() as usize).enumerate() {
        let i = i as u32;
        let want = if level == s.level { (s.value)([i % w, i / w % h, i / (w * h) + layer]) } else { [0; 4] };
        for (got, want) in texel.chunks((f.bits / 8) as usize).zip(want) {
            bad += (got != &want.to_le_bytes()[..got.len()]) as usize;
        }
    }
    Ok(bad)
}
