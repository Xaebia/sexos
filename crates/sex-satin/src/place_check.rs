// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What a texture and a model cost where they lie: the same work timed by the GPU, on a
//! device with memory of the GPU's own ([`Device::add_local`]) or without. Each returns the
//! result, the same wherever things lie.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Bound, Device, Error, Queue};
use crate::draw::{Compare, State};
use crate::image::{Format, Sampler};
use crate::render::{Color, Draw, GraphicsPipeline, Pass};
use crate::tiled::Shape;
use crate::tune::time;
use crate::rays_check::Again;
use sex_bobbin::{samples, sm86::TexDim};

/// Samples each lane takes in [`textures`].
pub const SAMPLES_EACH: u32 = 16;

fn shape(side: u32, vk: u32) -> Result<Shape, Error> {
    let format = Format::from_vk(vk).ok_or(Error::Bindings)?;
    Ok(Shape { dim: TexDim::D2, width: side, height: side, depth: 1, layers: 1, levels: 1, format })
}

/// One number for a result, to compare.
pub fn sum(texels: impl Iterator<Item = u32>) -> u64 {
    texels.fold(0, |s, t| s.wrapping_mul(31).wrapping_add(u64::from(t)))
}

/// The texture's RGBA8 texels.
pub fn texels(side: u32) -> Vec<u8> {
    let mut t = Vec::with_capacity((side * side * 4) as usize);
    (0..side * side).for_each(|i| t.extend((i.wrapping_mul(0x9e37_79b1) >> 3).to_le_bytes()));
    t
}

/// `across` x `across` small squares, two triangles each, as `scene.vert` reads them.
pub fn corners(across: u32) -> Vec<u32> {
    let n = across as f32;
    let mut words = Vec::with_capacity((across * across * 54) as usize);
    for i in 0..across * across {
        let (x, y) = ((i % across) as f32, (i / across) as f32);
        for [u, v] in [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            let at = [(x + u) * 2.0 / n - 1.0, (y + v) * 2.0 / n - 1.0, 0.5, 1.0];
            words.extend(at.iter().chain(&[x / n, y / n, 1.0 - u, 0.0, 0.0]).map(|w: &f32| w.to_bits()));
        }
    }
    words
}

/// What `scene.vert` is told: no turn, vertices from the first on.
pub fn view() -> [u32; 17] {
    let mut push = [0u32; 17];
    (0..4).for_each(|k| push[5 * k] = 1f32.to_bits());
    push
}

/// `side` x `side` lanes sample random places of an RGBA8 texture as big, filtered.
pub fn textures<Q: Queue>(dev: &mut Device<Q>, side: u32, again: Again) -> Result<Vec<u32>, Error> {
    let texture = dev.create_texture(shape(side, 37)?)?;
    dev.write_level(&texture, 0, 0, &texels(side))?;
    let sampler = dev.create_sampler(&Sampler { linear: true, ..Sampler::NEAREST })?;
    let out = dev.create_local_buffer(u64::from(side * side) * 4)?;
    let clock = dev.create_buffer(32)?;
    let pipeline = dev.create_pipeline(&samples::texture_speed())?;
    let sets = [Bound::Combined(&texture, &sampler), Bound::Buffer(&out)];
    let groups = [side.div_ceil(8), side.div_ceil(8), 1];
    while again(time(dev, &mut |c, dev, p| c.dispatch_bound(dev, p, &[&sets], &[side, SAMPLES_EACH], groups), &pipeline, &clock)?) {}
    let mut got = vec![0u32; (side * side) as usize];
    dev.read(&out, 0, &mut got)?;
    dev.destroy_pipeline(pipeline)?;
    dev.destroy_sampler(sampler);
    dev.destroy_image(texture)?;
    dev.destroy_buffer(out)?;
    dev.destroy_buffer(clock)?;
    Ok(got)
}

/// A picture of `across` x `across` small squares, two triangles each, with depth.
pub fn model<Q: Queue>(dev: &mut Device<Q>, side: u32, across: u32, again: Again) -> Result<Vec<u32>, Error> {
    let words = corners(across);
    let vertices = dev.create_local_buffer(4 * words.len() as u64)?;
    dev.write(&vertices, 0, &words)?;
    drop(words);
    let state = State { depth: Some(Compare::Less), ..State::default() };
    let pipeline = dev.create_graphics_pipeline(&samples::scene_vert(), &samples::scene_frag(), state)?;
    let got = drawn(dev, side, &pipeline, &[Bound::Buffer(&vertices)], &view(), 6 * across * across, again)?;
    dev.destroy_graphics_pipeline(pipeline)?;
    dev.destroy_buffer(vertices)?;
    Ok(got)
}

/// What `count` vertices leave on `side` x `side` pixels, with a depth where `pipeline`
/// compares one.
pub fn drawn<Q: Queue>(dev: &mut Device<Q>, side: u32, pipeline: &GraphicsPipeline, set: &[Bound], push: &[u32], count: u32, again: Again) -> Result<Vec<u32>, Error> {
    let target = dev.create_target(shape(side, 37)?)?;
    let depth = match pipeline.state.depth {
        Some(_) => Some(dev.create_target(shape(side, 100)?)?),
        None => None,
    };
    let clock = dev.create_buffer(32)?;
    loop {
        let mut c = dev.commands();
        c.timestamp(&clock, 0)?;
        c.begin(&Pass { colors: &[Color { target: (&target).into(), clear: Some([0; 4]) }], depth: depth.as_ref().map(Into::into), clear_depth: depth.as_ref().map(|_| 1.0), ..Pass::default() })?;
        c.draw(dev, pipeline, &[set], push, Draw::vertices(count))?;
        c.end()?;
        c.timestamp(&clock, 16)?;
        dev.submit(c)?;
        let mut w = [0u32; 8];
        dev.read(&clock, 0, &mut w)?;
        let at = |k: usize| u64::from(w[k]) | u64::from(w[k + 1]) << 32;
        if !again(at(6).saturating_sub(at(2))) {
            break;
        }
    }
    let mut got = vec![0u8; (side * side * 4) as usize];
    dev.read_level(&target, 0, 0, &mut got)?;
    dev.destroy_image(target)?;
    depth.map_or(Ok(()), |d| dev.destroy_image(d))?;
    dev.destroy_buffer(clock)?;
    Ok(got.chunks(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}
