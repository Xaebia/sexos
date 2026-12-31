// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Satin's compute API: the Vulkan compute model (device memory, buffers, pipelines,
//! command buffers, queue submit) over one GPU queue, in plain Rust.
//!
//! A [`Device`] owns one host-visible address range of GPU memory and sub-allocates
//! everything in it: buffers, shader code, the root tables and QMDs of recorded
//! dispatches, push buffers and its fence word. The [`Queue`] trait is the only thing a
//! platform provides: CPU access to that range and "run these push words, return when
//! the GPU is done". On the x17 that is an NVK v3 context of `sexgpu-nv`; in the host
//! tests it is Satin's simulated GA104.
//!
//! Mapping to Vulkan: `vkAllocateMemory` + `vkCreateBuffer` = [`Device::create_buffer`],
//! `vkCreateComputePipelines` = [`Device::create_pipeline`] (SPIR-V compiled by Bobbin),
//! descriptor sets + push constants = the arguments of [`Commands::dispatch`],
//! `vkCreateImage` + `vkCreateImageView` = [`Device::create_image`] (linear 2D images),
//! [`Device::create_texture`] and [`Device::create_view`] (tiled ones of every shape),
//! `vkCreateSampler` = [`Device::create_sampler`], both used through
//! [`Commands::dispatch_bound`]; `vkCmdPipelineBarrier` = [`Commands::barrier`] (dispatches recorded back to back are
//! also separated by one, so a later dispatch always sees an earlier one's writes),
//! `vkQueueSubmit` + `vkWaitForFences` = [`Device::submit`], or [`Device::start`] and
//! [`Device::finish`] apart. Drawing is in [`crate::render`].

use alloc::vec::Vec;

use crate::dispatch::{self, Slots};
use crate::draw;
use crate::heap::{self, Heap, Kind};
use crate::image::{self, Format, Image2d, Sampler};
use crate::push::{self, ComputeSetup, Push};
use crate::root::{self, Root};
use crate::tiled::{self, Shape, Tiled, View};
use sex_bobbin::sm86::TexDim;
use sex_bobbin::{ImageKind, Kernel};

/// The platform half: CPU access to the device's memory range and one GPU queue.
pub trait Queue {
    /// Writes `words` at GPU address `va` (inside the device's range) from the CPU.
    fn write(&mut self, va: u64, words: &[u32]);
    /// Reads `out.len()` words at GPU address `va` from the CPU.
    fn read(&mut self, va: u64, out: &mut [u32]);
    /// Runs `words` push-buffer words found at `va` and returns once the GPU has
    /// finished them (all earlier work on this queue included).
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str>;
    /// Starts `words` push-buffer words found at `va` and returns a ticket for
    /// [`Queue::wait`] without waiting for the GPU. Work runs in the order it was
    /// started. A queue that can't do that runs them here, as `execute` does.
    fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        self.execute(va, words).map(|()| 0)
    }
    /// Returns once the GPU has finished the work `start` gave this ticket for.
    fn wait(&mut self, _ticket: u64) -> Result<(), &'static str> {
        Ok(())
    }
    /// `execute`, calling `poll` again and again while the GPU works, until it returns
    /// true. A queue that cannot look while it waits never calls it.
    fn execute_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut dyn Queue) -> bool) -> Result<(), &'static str> {
        let _ = poll;
        self.execute(va, words)
    }
}

impl<T: Queue + ?Sized> Queue for &mut T {
    fn write(&mut self, va: u64, words: &[u32]) {
        (**self).write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        (**self).read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        (**self).execute(va, words)
    }
    fn start(&mut self, va: u64, words: u32) -> Result<u64, &'static str> {
        (**self).start(va, words)
    }
    fn wait(&mut self, ticket: u64) -> Result<(), &'static str> {
        (**self).wait(ticket)
    }
    fn execute_while(&mut self, va: u64, words: u32, poll: &mut dyn FnMut(&mut dyn Queue) -> bool) -> Result<(), &'static str> {
        (**self).execute_while(va, words, poll)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Memory(heap::Error),
    Compile,
    Push(push::Error),
    Dispatch(dispatch::Error),
    Root(root::Error),
    /// Too many words for one push buffer segment (GPFIFO entry limit).
    TooLong,
    /// The queue said the GPU did not finish (`lost`, `timeout`, ...).
    Queue(&'static str),
    /// The GPU finished but the fence word is not the one this submit released.
    Fence { want: u32, got: u32 },
    Image(image::Error),
    /// Every texture header or sampler slot is taken.
    TooManyImages,
    /// More buffers than the root table has bindings, or a wrong push size.
    Bindings,
    /// Drawing outside of a render pass, dispatching or submitting inside of one, or a
    /// pass without the target a pipeline draws into.
    Pass,
}

impl From<heap::Error> for Error {
    fn from(e: heap::Error) -> Self {
        Error::Memory(e)
    }
}
impl From<push::Error> for Error {
    fn from(e: push::Error) -> Self {
        Error::Push(e)
    }
}
impl From<dispatch::Error> for Error {
    fn from(e: dispatch::Error) -> Self {
        Error::Dispatch(e)
    }
}
impl From<root::Error> for Error {
    fn from(e: root::Error) -> Self {
        Error::Root(e)
    }
}

impl From<image::Error> for Error {
    fn from(e: image::Error) -> Self {
        Error::Image(e)
    }
}

/// How an image's texels lie in its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Linear(Image2d),
    Tiled(Tiled),
}

/// An image, or a view of one, as shaders see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub buffer: Buffer,
    pub layout: Layout,
    /// The shape a shader must declare it as.
    pub dim: TexDim,
    header: u32,
    /// Made by [`Device::create_view`]: the memory is another image's.
    view: bool,
}

impl Image {
    pub fn format(&self) -> Format {
        match self.layout {
            Layout::Linear(i) => i.format,
            Layout::Tiled(t) => t.shape.format,
        }
    }
}

/// A sampler made by [`Device::create_sampler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerSlot(u32);

/// What one descriptor binding holds.
#[derive(Clone, Copy, Debug)]
pub enum Bound<'a> {
    Buffer(&'a Buffer),
    /// A storage image, or a sampled image without its sampler.
    Image(&'a Image),
    Combined(&'a Image, &'a SamplerSlot),
    Sampler(&'a SamplerSlot),
}

/// The texture header and sampler pools. Entry 0 of each stays empty (all zero), so a
/// forgotten handle names no image.
struct Pools {
    at: u64,
    headers: Vec<bool>,
    samplers: Vec<bool>,
}

const HEADERS: usize = 1024;
const SAMPLERS: usize = 256;
const POOL_BYTES: u64 = ((HEADERS + SAMPLERS) * 32) as u64;

fn take(used: &mut [bool]) -> Result<u32, Error> {
    let i = used.iter().position(|u| !u).ok_or(Error::TooManyImages)?;
    used[i] = true;
    Ok(i as u32)
}

/// A storage buffer: `bytes` of GPU memory at `va`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub va: u64,
    pub bytes: u64,
}

/// A compute pipeline: Bobbin's machine code, uploaded once.
pub struct Pipeline {
    pub kernel: Kernel,
    pub program: u64,
    code_bytes: u64,
}

/// A command buffer being recorded: push words plus the per-dispatch memory (root
/// tables, QMDs) they point at, which is freed when the submit completes.
pub struct Commands {
    pub(crate) words: Vec<u32>,
    transient: Vec<(u64, u64)>,
    pub(crate) dispatches: u32,
    /// Inside a render pass: how many color targets it has, and whether a depth target.
    pub(crate) pass: Option<(u32, bool)>,
    pub(crate) draws: bool,
    /// The 3D engine had the last word, not the compute engine. Waits and clocks go
    /// through the one that did: going from one to the other costs microseconds.
    pub(crate) on_3d: bool,
}

/// Work the GPU has been given and may still be doing ([`Device::start`]): hand it back
/// to [`Device::finish`], which also frees the memory it uses. Dropped instead, that
/// memory stays taken, since the GPU may still read it.
#[must_use]
pub struct Flight {
    ticket: u64,
    fence: u32,
    transient: Vec<(u64, u64)>,
}

/// Root tables and QMDs are 256-byte aligned (`QMD_ADDRESS_SHIFTED8`, constant buffers).
const SLOT_ALIGN: u64 = 256;
const QMD_BYTES: u64 = 256;
/// What one copy to or from the GPU's own memory moves at most: 1 MiB.
const STAGE_WORDS: usize = 1 << 18;
/// Shader code: 256-byte aligned, plus 256 bytes of slack after it (the instruction
/// prefetcher may read past the last instruction).
const CODE_ALIGN: u64 = 256;
/// One GPFIFO entry carries at most 2^21 - 1 words.
const MAX_SEGMENT_WORDS: usize = (1 << 21) - 1;
const FENCE_BASE: u32 = 0x5a71_0000;

pub struct Device<Q: Queue> {
    pub queue: Q,
    pub(crate) heap: Heap,
    /// The GPU's own memory, if any was added, and the shader that reaches it.
    local: Option<(Heap, Pipeline)>,
    /// The part of it for pictures to draw into, if any.
    targets: Option<Heap>,
    setup: ComputeSetup,
    set_up: bool,
    pools: Option<Pools>,
    pools_bound: bool,
    /// The same two for the 3D engine, whose setup waits for the first drawing.
    draw_set_up: bool,
    draw_pools_bound: bool,
    /// How the last submit ended ([`Commands::on_3d`]).
    on_3d: bool,
    fence: u64,
    point: u32,
}

impl<Q: Queue> Device<Q> {
    /// A device over `[base, base + bytes)` of host-visible GPU memory that `queue`
    /// reaches. `setup` places the scratch (local) memory; it is sent with the first
    /// submit.
    pub fn new(queue: Q, base: u64, bytes: u64, setup: ComputeSetup) -> Result<Self, Error> {
        let mut heap = Heap::new(Kind::Sysmem, base, bytes);
        let fence = heap.alloc(16, 16)?;
        let mut d = Device { queue, heap, local: None, targets: None, setup, set_up: false, pools: None, pools_bound: false, draw_set_up: false, draw_pools_bound: false, on_3d: false, fence, point: 0 };
        d.queue.write(fence, &[0]);
        Ok(d)
    }

    pub fn used(&self) -> u64 {
        self.heap.used() + self.local.iter().map(|l| &l.0).chain(&self.targets).map(Heap::used).sum::<u64>()
    }

    /// Gives the device `[base, base + bytes)` of the GPU's own memory (VRAM), which the CPU
    /// need not reach. Images, ray tracing scenes and shader code go there from now on.
    /// Mapped with [`tiled::PTE_KIND`].
    pub fn add_local(&mut self, base: u64, bytes: u64) -> Result<(), Error> {
        let copy = self.create_pipeline(&sex_bobbin::samples::copy_words())?;
        self.local = Some((Heap::new(Kind::Vram, base, bytes), copy));
        Ok(())
    }

    /// Gives the device more of the GPU's own memory, mapped with
    /// [`tiled::COMPRESSED_KIND`] in pages of [`tiled::COMPRESSED_PAGE`] or larger, for
    /// [`Device::create_target`]. After [`Device::add_local`].
    pub fn add_targets(&mut self, base: u64, bytes: u64) -> Result<(), Error> {
        if self.local.is_none() || base % tiled::COMPRESSED_PAGE != 0 {
            return Err(Error::Bindings);
        }
        self.targets = Some(Heap::new(Kind::Vram, base, bytes));
        Ok(())
    }

    /// A buffer in the GPU's own memory where there is any left, otherwise like
    /// [`Device::create_buffer`]. Its contents are undefined. [`Device::write`] and
    /// [`Device::read`] work as on any other, by way of a copy that the GPU makes.
    pub fn create_local_buffer(&mut self, bytes: u64) -> Result<Buffer, Error> {
        let bytes = (bytes + 3) & !3;
        match self.local.as_mut().map(|l| l.0.alloc(bytes.max(4), SLOT_ALIGN)) {
            Some(Ok(va)) => Ok(Buffer { va, bytes }),
            _ => self.create_buffer(bytes),
        }
    }

    /// The same, but zero-filled.
    fn zeroed_local(&mut self, bytes: u64, align: u64) -> Result<Buffer, Error> {
        let bytes = (bytes + 3) & !3;
        let Some(Ok(va)) = self.local.as_mut().map(|l| l.0.alloc(bytes.max(4), align)) else { return self.zeroed(bytes, align) };
        self.zero(Buffer { va, bytes })
    }

    /// Clears `b`, in the GPU's own memory.
    fn zero(&mut self, b: Buffer) -> Result<Buffer, Error> {
        let bytes = b.bytes;
        let words = (bytes / 4) as usize;
        let zero = alloc::vec![0; words.min(STAGE_WORDS)];
        for first in (0..words).step_by(STAGE_WORDS) {
            self.write(&b, first, &zero[..(words - first).min(STAGE_WORDS)])?;
        }
        Ok(b)
    }

    fn is_local(&self, va: u64) -> bool {
        self.local.iter().map(|l| &l.0).chain(&self.targets).any(|h| va >= h.base && va - h.base < h.size)
    }

    /// Copies between buffers on the GPU and waits for it.
    fn copy(&mut self, to: &Buffer, from: &Buffer) -> Result<(), Error> {
        let Some((heap, copy)) = self.local.take() else { return Err(Error::Bindings) };
        // Shaders take buffers from 16-byte steps on.
        let whole = |b: &Buffer| (Buffer { va: b.va & !15, bytes: b.bytes + b.va % 16 }, (b.va % 16 / 4) as u32);
        let ((to, first_to), (from, first_from), words) = (whole(to), whole(from), (to.bytes / 4) as u32);
        let mut c = self.commands();
        let r = c.dispatch(self, &copy, &[&to, &from], &[words, first_to, first_from], [words.div_ceil(64), 1, 1]);
        let r = r.and_then(|()| self.submit(c));
        self.local = Some((heap, copy));
        r
    }

    /// Runs `f` on each part of `b` that one copy moves: a buffer the CPU reaches, the part
    /// itself, and where it starts, in words.
    fn staged(&mut self, b: &Buffer, first: usize, words: usize, f: &mut dyn FnMut(&mut Self, &Buffer, &Buffer, usize) -> Result<(), Error>) -> Result<(), Error> {
        let mut at = 0;
        while at < words {
            let n = (words - at).min(STAGE_WORDS);
            let part = Buffer { va: b.va + (first + at) as u64 * 4, bytes: n as u64 * 4 };
            let stage = self.create_buffer(part.bytes)?;
            let r = f(self, &stage, &part, at);
            self.destroy_buffer(stage)?;
            r?;
            at += n;
        }
        Ok(())
    }

    /// `vkCreateBuffer` + memory: zero-filled.
    pub fn create_buffer(&mut self, bytes: u64) -> Result<Buffer, Error> {
        self.zeroed(bytes, SLOT_ALIGN)
    }

    fn zeroed(&mut self, bytes: u64, align: u64) -> Result<Buffer, Error> {
        let bytes = (bytes + 3) & !3;
        let va = self.heap.alloc(bytes.max(4), align)?;
        let zero = [0u32; 256];
        let mut at = 0;
        while at < bytes {
            let n = ((bytes - at) / 4).min(256) as usize;
            self.queue.write(va + at, &zero[..n]);
            at += n as u64 * 4;
        }
        Ok(Buffer { va, bytes })
    }

    pub fn destroy_buffer(&mut self, b: Buffer) -> Result<(), Error> {
        let own = self.local.iter_mut().map(|l| &mut l.0).chain(&mut self.targets).find(|h| b.va >= h.base && b.va - h.base < h.size);
        Ok(own.unwrap_or(&mut self.heap).free(b.va, b.bytes.max(4))?)
    }

    fn pools(&mut self) -> Result<&mut Pools, Error> {
        if self.pools.is_none() {
            let b = self.create_buffer(POOL_BYTES)?;
            let (mut headers, mut samplers) = (alloc::vec![false; HEADERS], alloc::vec![false; SAMPLERS]);
            headers[0] = true;
            samplers[0] = true;
            self.pools = Some(Pools { at: b.va, headers, samplers });
        }
        self.pools.as_mut().ok_or(Error::TooManyImages)
    }

    /// `vkCreateImage` with linear tiling, its memory (zero-filled) and its view.
    pub fn create_image(&mut self, width: u32, height: u32, format: Format) -> Result<Image, Error> {
        if width == 0 || height == 0 || width > image::MAX_SIDE || height > image::MAX_SIDE {
            return Err(image::Error::Size.into());
        }
        let pitch = Image2d::pitch_for(width, format);
        let buffer = self.zeroed_local(u64::from(pitch) * u64::from(height), SLOT_ALIGN)?;
        let desc = Image2d { va: buffer.va, width, height, pitch, format };
        self.image(buffer, desc.header(), Layout::Linear(desc), TexDim::D2)
    }

    /// `vkCreateImage` with optimal tiling, its memory (zero-filled) and the view of all
    /// of it. The device's memory must be mapped with [`tiled::PTE_KIND`].
    pub fn create_texture(&mut self, shape: Shape) -> Result<Image, Error> {
        shape.check()?;
        let buffer = self.zeroed_local(shape.bytes(), tiled::ALIGN)?;
        self.texture(buffer, shape, false)
    }

    /// The same for a picture to draw into, compressed while [`Device::add_targets`]'s
    /// memory lasts. Everything else works on it as on any texture.
    pub fn create_target(&mut self, shape: Shape) -> Result<Image, Error> {
        shape.check()?;
        let bytes = shape.bytes().next_multiple_of(tiled::COMPRESSED_PAGE);
        let Some(Ok(va)) = self.targets.as_mut().map(|h| h.alloc(bytes, tiled::COMPRESSED_PAGE)) else { return self.create_texture(shape) };
        let buffer = self.zero(Buffer { va, bytes })?;
        self.texture(buffer, shape, true)
    }

    fn texture(&mut self, buffer: Buffer, shape: Shape, compressed: bool) -> Result<Image, Error> {
        let t = Tiled { va: buffer.va, shape, compressed };
        self.image(buffer, t.header(&shape.whole()), Layout::Tiled(t), shape.dim)
    }

    /// `vkCreateImageView`: some levels and layers of a texture, as `view.dim`. A shader
    /// sees a storage cube as a [`TexDim::D2Array`] of faces. Destroy it before the
    /// texture.
    pub fn create_view(&mut self, of: &Image, view: &View) -> Result<Image, Error> {
        let Layout::Tiled(t) = of.layout else { return Err(image::Error::View.into()) };
        let header = self.header(&t.header(view)?)?;
        Ok(Image { header, dim: view.dim, view: true, ..*of })
    }

    /// Writes a texture header into the pool: its index.
    fn header(&mut self, words: &[u32; 8]) -> Result<u32, Error> {
        let p = self.pools()?;
        let (i, at) = (take(&mut p.headers)?, p.at);
        self.queue.write(at + 32 * u64::from(i), words);
        Ok(i)
    }

    /// An image over a buffer made for it, which goes if there is no header.
    fn image(&mut self, buffer: Buffer, words: Result<[u32; 8], image::Error>, layout: Layout, dim: TexDim) -> Result<Image, Error> {
        match words.map_err(Error::from).and_then(|w| self.header(&w)) {
            Ok(header) => Ok(Image { buffer, layout, dim, header, view: false }),
            Err(e) => {
                self.destroy_buffer(buffer)?;
                Err(e)
            }
        }
    }

    pub fn destroy_image(&mut self, i: Image) -> Result<(), Error> {
        if let Some(p) = self.pools.as_mut() {
            p.headers[i.header as usize] = false;
        }
        if i.view { Ok(()) } else { self.destroy_buffer(i.buffer) }
    }

    /// Writes one level of one layer of a texture from the CPU: `texels` (or compressed
    /// blocks) packed row after row, slice after slice.
    pub fn write_level(&mut self, i: &Image, level: u32, layer: u32, texels: &[u8]) -> Result<(), Error> {
        let (first, l, row) = level_of(i, level, layer, texels.len())?;
        // Past a row's end is padding, or nothing.
        let mut words = alloc::vec![0u32; (l.bytes / 4) as usize];
        for (n, bytes) in texels.chunks(row).enumerate() {
            let (y, z) = (n as u32 % l.height, n as u32 / l.height);
            for (x, part) in bytes.chunks(16).enumerate() {
                let at = l.at(16 * x as u32, y, z) as usize / 4;
                for (w, b) in words[at..at + 4].iter_mut().zip(part.chunks(4)) {
                    let mut all = [0; 4];
                    all[..b.len()].copy_from_slice(b);
                    *w = u32::from_le_bytes(all);
                }
            }
        }
        self.write(&i.buffer, first, &words)
    }

    /// Reads one level of one layer, packed as [`Device::write_level`] takes it.
    pub fn read_level(&mut self, i: &Image, level: u32, layer: u32, texels: &mut [u8]) -> Result<(), Error> {
        let (first, l, row) = level_of(i, level, layer, texels.len())?;
        let mut words = alloc::vec![0u32; (l.bytes / 4) as usize];
        self.read(&i.buffer, first, &mut words)?;
        for (n, bytes) in texels.chunks_mut(row).enumerate() {
            let (y, z) = (n as u32 % l.height, n as u32 / l.height);
            for (x, part) in bytes.chunks_mut(16).enumerate() {
                let at = l.at(16 * x as u32, y, z) as usize / 4;
                for (b, w) in part.iter_mut().zip(words[at..at + 4].iter().flat_map(|w| w.to_le_bytes())) {
                    *b = w;
                }
            }
        }
        Ok(())
    }

    /// `vkCreateSampler`.
    pub fn create_sampler(&mut self, s: &Sampler) -> Result<SamplerSlot, Error> {
        let p = self.pools()?;
        let i = take(&mut p.samplers)?;
        let at = p.at + 32 * (HEADERS as u64 + u64::from(i));
        self.queue.write(at, &s.entry());
        Ok(SamplerSlot(i))
    }

    pub fn destroy_sampler(&mut self, s: SamplerSlot) {
        if let Some(p) = self.pools.as_mut() {
            p.samplers[s.0 as usize] = false;
        }
    }

    /// Writes `words` into `b` from word `first` on (a mapped `vkMapMemory` write).
    pub fn write(&mut self, b: &Buffer, first: usize, words: &[u32]) -> Result<(), Error> {
        if (first + words.len()) as u64 * 4 > b.bytes {
            return Err(Error::Bindings);
        }
        if self.is_local(b.va) {
            return self.staged(b, first, words.len(), &mut |dev, stage, part, at| {
                dev.queue.write(stage.va, &words[at..][..part.bytes as usize / 4]);
                dev.copy(part, stage)
            });
        }
        self.queue.write(b.va + first as u64 * 4, words);
        Ok(())
    }

    pub fn read(&mut self, b: &Buffer, first: usize, out: &mut [u32]) -> Result<(), Error> {
        if (first + out.len()) as u64 * 4 > b.bytes {
            return Err(Error::Bindings);
        }
        if self.is_local(b.va) {
            return self.staged(b, first, out.len(), &mut |dev, stage, part, at| {
                dev.copy(stage, part)?;
                dev.queue.read(stage.va, &mut out[at..][..part.bytes as usize / 4]);
                Ok(())
            });
        }
        self.queue.read(b.va + first as u64 * 4, out);
        Ok(())
    }

    /// `vkCreateComputePipelines` from one SPIR-V compute module. Ray queries go to the ray
    /// tracing cores.
    pub fn create_pipeline(&mut self, spirv: &[u32]) -> Result<Pipeline, Error> {
        self.create_pipeline_with(spirv, &sex_bobbin::Options { ray_cores: true, ..Default::default() })
    }

    /// The same, compiled as `how` says.
    pub fn create_pipeline_with(&mut self, spirv: &[u32], how: &sex_bobbin::Options) -> Result<Pipeline, Error> {
        let kernel = sex_bobbin::compile_with(spirv, how).map_err(|_| Error::Compile)?;
        self.pipeline_from(kernel)
    }

    /// A pipeline from an already compiled kernel (Bobbin's hand-built tensor tiles).
    pub fn pipeline_from(&mut self, kernel: Kernel) -> Result<Pipeline, Error> {
        let (program, code_bytes) = self.upload_code(&[], &kernel.bytes)?;
        Ok(Pipeline { kernel, program, code_bytes })
    }

    /// Writes a program, after its header if it has one: its address and size.
    pub(crate) fn upload_code(&mut self, header: &[u32], code: &[u8]) -> Result<(u64, u64), Error> {
        let bytes = 4 * header.len() as u64 + ((code.len() as u64 + 3) & !3) + 256;
        let own = self.local.as_mut().and_then(|l| l.0.alloc(bytes, CODE_ALIGN).ok());
        let at = own.map_or_else(|| self.heap.alloc(bytes, CODE_ALIGN), Ok)?;
        let mut words = header.to_vec();
        words.extend(code.chunks(4).map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        }));
        words.resize((bytes / 4) as usize, 0);
        self.write(&Buffer { va: at, bytes }, 0, &words)?;
        Ok((at, bytes))
    }

    /// Whether every thread can have this much scratch memory.
    pub(crate) fn has_local(&self, bytes: u32) -> bool {
        self.setup.local_per_tpc >= crate::qmd::local_per_tpc(bytes)
    }

    pub fn destroy_pipeline(&mut self, p: Pipeline) -> Result<(), Error> {
        self.destroy_buffer(Buffer { va: p.program, bytes: p.code_bytes })
    }

    pub fn commands(&self) -> Commands {
        Commands { words: Vec::new(), transient: Vec::new(), dispatches: 0, pass: None, draws: false, on_3d: self.on_3d }
    }

    /// `vkQueueSubmit` + wait: runs `c` and returns once the GPU has finished it and
    /// its fence word arrived. The command buffer's transient memory is freed whatever
    /// the outcome.
    pub fn submit(&mut self, c: Commands) -> Result<(), Error> {
        let flight = self.start(c)?;
        self.finish(flight)
    }

    /// `vkQueueSubmit`: gives `c` to the GPU and returns. Several may be out at once;
    /// they run in the order they were started, each after the one before it is done.
    pub fn start(&mut self, mut c: Commands) -> Result<Flight, Error> {
        match self.launch(&mut c) {
            Ok((ticket, fence)) => Ok(Flight { ticket, fence, transient: c.transient }),
            Err(e) => {
                self.release(&c.transient);
                Err(e)
            }
        }
    }

    /// `vkWaitForFences`: returns once the GPU has finished `flight` and its fence word
    /// arrived, and frees its transient memory whatever the outcome.
    pub fn finish(&mut self, flight: Flight) -> Result<(), Error> {
        let r = self.queue.wait(flight.ticket);
        self.release(&flight.transient);
        if r.is_err() {
            self.set_up = false;
            self.pools_bound = false;
            self.draw_set_up = false;
            self.draw_pools_bound = false;
        }
        r.map_err(Error::Queue)?;
        let mut got = [0u32];
        self.queue.read(self.fence, &mut got);
        // Work started later may have moved the fence on already.
        if got[0].wrapping_sub(flight.fence) >= 1 << 31 {
            return Err(Error::Fence { want: flight.fence, got: got[0] });
        }
        Ok(())
    }

    fn release(&mut self, transient: &[(u64, u64)]) {
        for &(va, bytes) in transient {
            let _ = self.heap.free(va, bytes);
        }
    }

    fn launch(&mut self, c: &mut Commands) -> Result<(u64, u32), Error> {
        let (at, words, want) = self.prepare(c)?;
        let ticket = self.queue.start(at, words).map_err(Error::Queue)?;
        self.bound(c);
        Ok((ticket, want))
    }

    /// Notes what the queue's channel now has set up.
    fn bound(&mut self, c: &Commands) {
        self.set_up = true;
        self.pools_bound = self.pools.is_some();
        self.on_3d = c.on_3d;
        if c.draws {
            self.draw_set_up = true;
            self.draw_pools_bound = self.pools.is_some();
        }
    }

    /// [`Device::submit`], calling `serve` while the GPU works where the queue can. Call
    /// it once more afterwards: the last look may come before the GPU's last word.
    pub fn submit_while(&mut self, mut c: Commands, serve: &mut dyn FnMut(&mut dyn Queue)) -> Result<(), Error> {
        let r = self.run(&mut c, serve);
        self.release(&c.transient);
        r
    }

    fn run(&mut self, c: &mut Commands, serve: &mut dyn FnMut(&mut dyn Queue)) -> Result<(), Error> {
        let (at, words, want) = self.prepare(c)?;
        let fence = self.fence;
        let r = self.queue.execute_while(at, words, &mut |q| {
            serve(q);
            let mut got = [0u32];
            q.read(fence, &mut got);
            got[0] == want
        });
        r.map_err(Error::Queue)?;
        self.bound(c);
        let mut got = [0u32];
        self.queue.read(self.fence, &mut got);
        if got[0] != want {
            return Err(Error::Fence { want, got: got[0] });
        }
        Ok(())
    }

    /// Checks `c`, writes its push buffer, and hands back where it is, how long, and the
    /// fence value it ends with.
    fn prepare(&mut self, c: &mut Commands) -> Result<(u64, u32, u32), Error> {
        if c.pass.is_some() {
            return Err(Error::Pass);
        }
        self.point = self.point.wrapping_add(1);
        let want = FENCE_BASE.wrapping_add(self.point);
        let mut head = alloc::vec![0u32; if c.draws { 1024 } else { 32 }];
        let mut p = Push::new(&mut head);
        if !self.set_up {
            push::compute_setup(&mut p, &self.setup)?;
        }
        let pools = self.pools.as_ref().map(|pools| push::TexturePools {
            header_pool: pools.at,
            headers: HEADERS as u32,
            sampler_pool: pools.at + 32 * HEADERS as u64,
            samplers: SAMPLERS as u32,
        });
        if let (Some(pools), false) = (&pools, self.pools_bound) {
            push::texture_pools(&mut p, pools)?;
        }
        if c.draws {
            if !self.draw_set_up {
                let s = &self.setup;
                // Bytes for each of a TPC's two SMs of 16 warps.
                let local = (s.local_per_tpc > 0).then(|| (s.local_memory, s.local_memory_bytes & !0x1_ffff, (s.local_per_tpc / 32) as u32));
                draw::setup(&mut p, local)?;
            }
            if let (Some(pools), false) = (&pools, self.draw_pools_bound) {
                draw::texture_pools(&mut p, pools)?;
            }
            draw::invalidate(&mut p)?;
        }
        let head_len = p.len();
        let mut tail = [0u32; 32];
        let mut t = Push::new(&mut tail);
        if c.on_3d {
            draw::wait_for_idle(&mut t)?;
            draw::release_semaphore(&mut t, self.fence, want, false)?;
        } else {
            push::wait_for_idle(&mut t)?;
            push::release_semaphore(&mut t, self.fence, want)?;
        }
        let tail_len = t.len();
        let mut seg: Vec<u32> = Vec::with_capacity(head_len + c.words.len() + tail_len);
        seg.extend_from_slice(&head[..head_len]);
        seg.extend_from_slice(&c.words);
        seg.extend_from_slice(&tail[..tail_len]);
        if seg.len() > MAX_SEGMENT_WORDS {
            return Err(Error::TooLong);
        }
        let bytes = seg.len() as u64 * 4;
        let at = self.heap.alloc(bytes, SLOT_ALIGN)?;
        c.transient.push((at, bytes));
        self.queue.write(at, &seg);
        Ok((at, seg.len() as u32, want))
    }
}

/// Where a level of a layer starts, its layout, and the bytes in a row; `bytes` must be
/// its exact size.
/// Where one level of one layer starts in the image's buffer, in words; the level; and the
/// bytes of a row of texels.
fn level_of(i: &Image, level: u32, layer: u32, bytes: usize) -> Result<(usize, tiled::Level, usize), Error> {
    let Layout::Tiled(t) = i.layout else { return Err(image::Error::View.into()) };
    if level >= t.shape.levels || layer >= t.shape.layers {
        return Err(image::Error::View.into());
    }
    let l = t.shape.level(level);
    let row = l.width as usize * t.shape.format.block_bytes() as usize;
    if bytes != row * l.height as usize * l.depth as usize {
        return Err(image::Error::Size.into());
    }
    Ok(((u64::from(layer) * t.shape.layer_bytes() + l.offset) as usize / 4, l, row))
}

/// The root table that shows `sets` and the push constants to a kernel.
pub(crate) fn root_for(k: &Kernel, sets: &[&[Bound]], push_words: &[u32]) -> Result<Root, Error> {
    let at = |set: u32, binding: u32| sets.get(set as usize).and_then(|s| s.get(binding as usize)).copied();
    let mut root = Root::default();
    for &(set, binding, slot) in &k.sets {
        let Some(Bound::Buffer(b)) = at(set, binding) else { return Err(Error::Bindings) };
        root.set_buffer(slot, b.va, u32::try_from(b.bytes).map_err(|_| Error::Bindings)?)?;
    }
    let bound = |slot: u32| k.images.iter().find(|i| i.slot == slot).and_then(|i| at(i.set, i.binding));
    if k.images.iter().any(|i| {
        i.kind == ImageKind::Storage && matches!(at(i.set, i.binding), Some(Bound::Image(im)) if !im.format().storage())
    }) {
        return Err(Error::Bindings);
    }
    // A header of another shape than the shader's instructions name faults the GPU.
    for i in k.images.iter().filter(|i| i.kind != ImageKind::Sampler) {
        if matches!(at(i.set, i.binding), Some(Bound::Image(im) | Bound::Combined(im, _)) if im.dim != i.dim) {
            return Err(image::Error::Dim(i.slot).into());
        }
    }
    image::bind(
        k,
        &mut root,
        |slot| match bound(slot) {
            Some(Bound::Image(i) | Bound::Combined(i, _)) => Some(i.header),
            _ => None,
        },
        |slot| match bound(slot) {
            Some(Bound::Sampler(s) | Bound::Combined(_, s)) => Some(s.0),
            _ => None,
        },
    )?;
    root.set_push(0, push_words)?;
    Ok(root)
}

impl Commands {
    /// `vkCmdBindPipeline` + `vkCmdBindDescriptorSets` + `vkCmdPushConstants` +
    /// `vkCmdDispatch`: binding `i` is `buffers[i]`, push constants from byte 0.
    pub fn dispatch<Q: Queue>(
        &mut self,
        dev: &mut Device<Q>,
        p: &Pipeline,
        buffers: &[&Buffer],
        push_words: &[u32],
        groups: [u32; 3],
    ) -> Result<(), Error> {
        let mut root = Root::default();
        for (i, b) in buffers.iter().enumerate() {
            let bytes = u32::try_from(b.bytes).map_err(|_| Error::Bindings)?;
            root.set_buffer(i as u32, b.va, bytes)?;
        }
        root.set_push(0, push_words)?;
        self.launch(dev, p, &mut root, groups)
    }

    fn launch<Q: Queue>(&mut self, dev: &mut Device<Q>, p: &Pipeline, root: &mut Root, groups: [u32; 3]) -> Result<(), Error> {
        if self.pass.is_some() {
            return Err(Error::Pass);
        }
        let root_va = self.root_memory(dev)?;
        let qmd_va = dev.heap.alloc(QMD_BYTES, SLOT_ALIGN)?;
        self.transient.push((qmd_va, QMD_BYTES));
        if self.dispatches > 0 {
            self.barrier()?;
        }
        // The slots are this dispatch's alone until its flight is finished.
        let q = dispatch::build(&p.kernel, root, Slots { program: p.program, root: root_va, qmd: qmd_va }, groups, None)?;
        dev.queue.write(root_va, &root.0);
        dev.queue.write(qmd_va, &q.0);
        let mut buf = [0u32; 32];
        let mut pb = Push::new(&mut buf);
        dispatch::launch(&mut pb, &p.kernel, qmd_va)?;
        let n = pb.len();
        self.words.extend_from_slice(&buf[..n]);
        self.on_3d = false;
        self.dispatches += 1;
        Ok(())
    }

    /// Room for one root table until the submit completes.
    pub(crate) fn root_memory<Q: Queue>(&mut self, dev: &mut Device<Q>) -> Result<u64, Error> {
        let bytes = sex_bobbin::abi::ROOT_SIZE as u64;
        let at = dev.heap.alloc(bytes, SLOT_ALIGN)?;
        self.transient.push((at, bytes));
        Ok(at)
    }

    /// [`Commands::dispatch`] with descriptor sets: `sets[s][b]` is binding `b` of set
    /// `s`, placed in the root-table slot the kernel gave it ([`Kernel::slot`]).
    /// Bindings the kernel does not read are ignored.
    pub fn dispatch_sets<Q: Queue>(
        &mut self,
        dev: &mut Device<Q>,
        p: &Pipeline,
        sets: &[&[&Buffer]],
        push_words: &[u32],
        groups: [u32; 3],
    ) -> Result<(), Error> {
        let sets: Vec<Vec<Bound>> = sets.iter().map(|s| s.iter().map(|b| Bound::Buffer(b)).collect()).collect();
        let sets: Vec<&[Bound]> = sets.iter().map(|s| s.as_slice()).collect();
        self.dispatch_bound(dev, p, &sets, push_words, groups)
    }

    /// [`Commands::dispatch_sets`] with images and samplers among the bindings.
    pub fn dispatch_bound<Q: Queue>(
        &mut self,
        dev: &mut Device<Q>,
        p: &Pipeline,
        sets: &[&[Bound]],
        push_words: &[u32],
        groups: [u32; 3],
    ) -> Result<(), Error> {
        let mut root = root_for(&p.kernel, sets, push_words)?;
        self.launch(dev, p, &mut root, groups)
    }

    /// `vkCmdPipelineBarrier`: later work starts only after
    /// everything before has finished and its writes are visible.
    pub fn barrier(&mut self) -> Result<(), Error> {
        let mut buf = [0u32; 4];
        let mut p = Push::new(&mut buf);
        if self.on_3d { draw::wait_for_idle(&mut p)? } else { push::wait_for_idle(&mut p)? }
        let n = p.len();
        self.words.extend_from_slice(&buf[..n]);
        Ok(())
    }

    /// `vkCmdWriteTimestamp` once everything before has finished: the GPU's clock, in
    /// nanoseconds, goes to words 2 and 3 of the 16 bytes at `at` in `b`; word 0 becomes 1.
    pub fn timestamp(&mut self, b: &Buffer, at: u64) -> Result<(), Error> {
        if at % 16 != 0 || b.va % 16 != 0 || at + 16 > b.bytes {
            return Err(Error::Bindings);
        }
        if self.pass.is_some() {
            return Err(Error::Pass);
        }
        let mut buf = [0u32; 8];
        let mut p = Push::new(&mut buf);
        if self.on_3d {
            draw::release_semaphore(&mut p, b.va + at, 1, true)?;
        } else {
            self.barrier()?;
            push::write_timestamp(&mut p, b.va + at, 1)?;
        }
        let n = p.len();
        self.words.extend_from_slice(&buf[..n]);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}
