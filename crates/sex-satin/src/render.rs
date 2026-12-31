// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin's drawing API over [`crate::draw`]: Vulkan's dynamic rendering, in plain Rust.
//!
//! `vkCreateGraphicsPipelines` = [`Device::create_graphics_pipeline`] (both shaders are
//! compiled together, so the vertex shader only makes what the pixels need),
//! `vkCmdBeginRendering` = [`Commands::begin`], `vkCmdDraw` and `vkCmdDrawIndexed` =
//! [`Commands::draw`], `vkCmdEndRendering` = [`Commands::end`]. There are no vertex
//! buffers: vertex shaders read what they want from storage buffers. Draws and dispatches
//! may share a command buffer; each sees everything recorded before it.

use alloc::vec::Vec;

use crate::device::{Bound, Buffer, Commands, Device, Error, Image, Layout, Queue, SamplerSlot};
use crate::draw::{self, Area, Index, Samples, State, Surface, Targets, PIXEL, VERTEX};
use crate::image;
use crate::push::{self, Push};
use sex_bobbin::{samples, Kernel, Options};

/// One stage in GPU memory: its header, then its code.
struct Program {
    kernel: Kernel,
    at: u64,
    bytes: u64,
}

pub struct GraphicsPipeline {
    vertex: Program,
    fragment: Program,
    pub state: State,
}

impl GraphicsPipeline {
    /// The vertex and the fragment shader as Bobbin compiled them.
    pub fn kernels(&self) -> (&Kernel, &Kernel) {
        (&self.vertex.kernel, &self.fragment.kernel)
    }
}

/// One level of one layer of an image, to draw into.
#[derive(Clone, Copy, Debug)]
pub struct Attachment<'a> {
    pub image: &'a Image,
    pub level: u32,
    pub layer: u32,
}

impl<'a> From<&'a Image> for Attachment<'a> {
    fn from(image: &'a Image) -> Self {
        Attachment { image, level: 0, layer: 0 }
    }
}

impl Attachment<'_> {
    fn surface(&self) -> Result<Surface, Error> {
        match self.image.layout {
            Layout::Linear(i) if self.level == 0 && self.layer == 0 => {
                Ok(Surface { va: i.va, stride: i.pitch, width: i.width, height: i.height, format: i.format, tiled: None, compressed: false })
            }
            Layout::Tiled(t) if self.level < t.shape.levels && self.layer < t.shape.layers && t.shape.depth == 1 && t.shape.format.block_side() == 1 => {
                let l = t.shape.level(self.level);
                Ok(Surface {
                    va: t.va + u64::from(self.layer) * t.shape.layer_bytes() + l.offset,
                    stride: l.row_bytes() / t.shape.format.block_bytes(),
                    width: l.width,
                    height: l.height,
                    format: t.shape.format,
                    tiled: Some(l.block_gobs()),
                    compressed: t.compressed,
                })
            }
            _ => Err(image::Error::View.into()),
        }
    }
}

/// A color target, and what to start from: words of floats, or of integers for an integer
/// format. `None` keeps what is there.
#[derive(Clone, Copy, Debug)]
pub struct Color<'a> {
    pub target: Attachment<'a>,
    pub clear: Option<[u32; 4]>,
}

/// `VkRenderingInfo`. The fragment shader's location n goes to color n. The depth target is a tiled image of one 32-bit float.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pass<'a> {
    pub colors: &'a [Color<'a>],
    pub depth: Option<Attachment<'a>>,
    pub clear_depth: Option<f32>,
    /// With [`Samples::Four`], edges come out smooth once [`Commands::resolve`] has made
    /// one pixel of every four texels.
    pub samples: Samples,
}

/// What [`Commands::resolve`] draws with.
pub struct Resolver {
    pipeline: GraphicsPipeline,
    sampler: SamplerSlot,
}

/// `vkCmdDraw`, or `vkCmdDrawIndexed` with a buffer of indices.
#[derive(Clone, Copy, Debug)]
pub struct Draw<'a> {
    pub first: u32,
    pub count: u32,
    pub instances: u32,
    pub indices: Option<(&'a Buffer, Index)>,
}

impl Draw<'_> {
    pub fn vertices(count: u32) -> Self {
        Draw { first: 0, count, instances: 1, indices: None }
    }
}

impl<Q: Queue> Device<Q> {
    /// Ray queries go to the ray tracing cores.
    pub fn create_graphics_pipeline(&mut self, vertex: &[u32], fragment: &[u32], state: State) -> Result<GraphicsPipeline, Error> {
        self.create_graphics_pipeline_with(vertex, fragment, state, &Options { ray_cores: true, ..Options::default() })
    }

    pub fn create_graphics_pipeline_with(&mut self, vertex: &[u32], fragment: &[u32], state: State, how: &Options) -> Result<GraphicsPipeline, Error> {
        let (v, f) = sex_bobbin::compile_pair(vertex, fragment, how).map_err(|_| Error::Compile)?;
        self.graphics_pipeline_from((v, f), state)
    }

    /// A pipeline from a vertex and a fragment shader compiled together.
    pub fn graphics_pipeline_from(&mut self, (v, f): (Kernel, Kernel), state: State) -> Result<GraphicsPipeline, Error> {
        let vertex = self.program(v)?;
        match self.program(f) {
            Ok(fragment) => Ok(GraphicsPipeline { vertex, fragment, state }),
            Err(e) => {
                self.destroy_buffer(Buffer { va: vertex.at, bytes: vertex.bytes })?;
                Err(e)
            }
        }
    }

    pub fn destroy_graphics_pipeline(&mut self, p: GraphicsPipeline) -> Result<(), Error> {
        self.destroy_buffer(Buffer { va: p.vertex.at, bytes: p.vertex.bytes })?;
        self.destroy_buffer(Buffer { va: p.fragment.at, bytes: p.fragment.bytes })
    }

    pub fn create_resolver(&mut self) -> Result<Resolver, Error> {
        let pipeline = self.create_graphics_pipeline(&samples::resolve_vert(), &samples::resolve_frag(), State::default())?;
        match self.create_sampler(&image::Sampler { linear: true, ..image::Sampler::NEAREST }) {
            Ok(sampler) => Ok(Resolver { pipeline, sampler }),
            Err(e) => {
                self.destroy_graphics_pipeline(pipeline)?;
                Err(e)
            }
        }
    }

    pub fn destroy_resolver(&mut self, r: Resolver) -> Result<(), Error> {
        self.destroy_sampler(r.sampler);
        self.destroy_graphics_pipeline(r.pipeline)
    }

    fn program(&mut self, kernel: Kernel) -> Result<Program, Error> {
        let (at, bytes) = self.upload_code(&kernel.header, &kernel.bytes)?;
        Ok(Program { kernel, at, bytes })
    }
}

impl Commands {
    /// Starts drawing into the targets of `pass`, over all of their area.
    pub fn begin(&mut self, pass: &Pass) -> Result<(), Error> {
        if self.pass.is_some() {
            return Err(Error::Pass);
        }
        if self.dispatches > 0 {
            self.barrier()?;
            self.record(4, draw::invalidate)?;
        }
        let mut t = Targets { depth: pass.depth.map(|a| a.surface()).transpose()?, clear_depth: pass.clear_depth, samples: pass.samples, ..Targets::default() };
        if pass.colors.len() > draw::COLORS {
            return Err(Error::Pass);
        }
        for (i, c) in pass.colors.iter().enumerate() {
            t.colors[i] = Some(c.target.surface()?);
            t.clear_colors[i] = c.clear;
        }
        self.record(320, |p| draw::begin(p, &t))?;
        self.pass = Some((pass.colors.len() as u32, t.depth.is_some()));
        self.draws = true;
        self.on_3d = true;
        Ok(())
    }

    /// `vkCmdSetViewport`: the part of the targets that clip space covers.
    pub fn viewport(&mut self, a: Area) -> Result<(), Error> {
        self.pass.ok_or(Error::Pass)?;
        self.record(32, |p| draw::viewport(p, a))
    }

    /// `vkCmdSetScissor`: x, y, width and height outside of which no pixel changes.
    pub fn scissor(&mut self, r: Option<[u32; 4]>) -> Result<(), Error> {
        self.pass.ok_or(Error::Pass)?;
        self.record(8, |p| draw::scissor(p, r))
    }

    /// Both shaders see the same bindings and push constants, as in
    /// [`Commands::dispatch_bound`].
    pub fn draw<Q: Queue>(&mut self, dev: &mut Device<Q>, p: &GraphicsPipeline, sets: &[&[Bound]], push_words: &[u32], d: Draw) -> Result<(), Error> {
        let (colors, has_depth) = self.pass.ok_or(Error::Pass)?;
        if u32::from(p.fragment.kernel.io.colors) >> colors != 0 {
            return Err(Error::Pass);
        }
        let indexed = d.indices.is_some();
        if d.indices.is_some_and(|(b, width)| (u64::from(d.first) + u64::from(d.count)) << (width as u32) > b.bytes) {
            return Err(Error::Bindings);
        }
        for (slot, stage) in [(VERTEX, &p.vertex), (PIXEL, &p.fragment)] {
            let k = &stage.kernel;
            if k.local_bytes > 0 && !dev.has_local(k.local_bytes) {
                return Err(Error::Compile);
            }
            let root = crate::device::root_for(k, sets, push_words)?;
            let at = self.root_memory(dev)?;
            self.record(root.0.len() + 64, |pb| {
                if !k.images.is_empty() {
                    draw::invalidate_textures(pb)?;
                }
                draw::shader(pb, slot, stage.at, k.regs, (k.bytes.len() + 4 * k.header.len()) as u32)?;
                draw::constants(pb, slot, at, &root.0)
            })?;
        }
        self.record(160, |pb| {
            draw::state(pb, &p.state, has_depth, p.fragment.kernel.io.depth)?;
            if let Some((b, width)) = d.indices {
                draw::index_buffer(pb, b.va, b.bytes, width)?;
            }
            draw::draw(pb, indexed, d.first, d.count, d.instances)
        })
    }

    /// `vkCmdResolveImage`, averaging: a picture of [`Samples::Four`] into one half as wide
    /// and half as high. Not inside a pass. The format is one a sampler can blend.
    pub fn resolve<Q: Queue>(&mut self, dev: &mut Device<Q>, r: &Resolver, from: &Image, to: Attachment) -> Result<(), Error> {
        let (big, small) = (Attachment::from(from).surface()?, to.surface()?);
        if (big.width, big.height) != (2 * small.width, 2 * small.height) {
            return Err(image::Error::Size.into());
        }
        self.begin(&Pass { colors: &[Color { target: to, clear: None }], ..Pass::default() })?;
        self.draw(dev, &r.pipeline, &[&[Bound::Combined(from, &r.sampler)]], &[], Draw::vertices(3))?;
        self.end()
    }

    /// Ends the pass; later work sees what it drew.
    pub fn end(&mut self) -> Result<(), Error> {
        self.pass.take().ok_or(Error::Pass)?;
        self.record(8, draw::end)?;
        // A dispatch after it waits as it does for a dispatch.
        self.dispatches += 1;
        Ok(())
    }

    fn record(&mut self, words: usize, f: impl FnOnce(&mut Push) -> Result<(), push::Error>) -> Result<(), Error> {
        let mut buf: Vec<u32> = alloc::vec![0; words];
        let mut p = Push::new(&mut buf);
        f(&mut p)?;
        self.words.extend_from_slice(p.words());
        Ok(())
    }
}
