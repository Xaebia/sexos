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
//! `vkCreateSampler` = [`Device::create_sampler`], both used through
//! [`Commands::dispatch_bound`]; `vkCmdPipelineBarrier` = [`Commands::barrier`] (dispatches recorded back to back are
//! also separated by one, so a later dispatch always sees an earlier one's writes),
//! `vkQueueSubmit` + `vkWaitForFences` = [`Device::submit`], or [`Device::start`] and
//! [`Device::finish`] apart.

use alloc::vec::Vec;

use crate::dispatch::{self, Slots};
use crate::heap::{self, Heap, Kind};
use crate::image::{self, Format, Image2d, Sampler};
use crate::push::{self, ComputeSetup, Push};
use crate::root::{self, Root};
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

/// A linear 2D image: its texels are `buffer`'s bytes, `desc.pitch` from row to row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub buffer: Buffer,
    pub desc: Image2d,
    header: u32,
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
    words: Vec<u32>,
    transient: Vec<(u64, u64)>,
    dispatches: u32,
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
/// Shader code: 256-byte aligned, plus 256 bytes of slack after it (the instruction
/// prefetcher may read past the last instruction).
const CODE_ALIGN: u64 = 256;
/// One GPFIFO entry carries at most 2^21 - 1 words.
const MAX_SEGMENT_WORDS: usize = (1 << 21) - 1;
const FENCE_BASE: u32 = 0x5a71_0000;

pub struct Device<Q: Queue> {
    pub queue: Q,
    heap: Heap,
    setup: ComputeSetup,
    set_up: bool,
    pools: Option<Pools>,
    pools_bound: bool,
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
        let mut d = Device { queue, heap, setup, set_up: false, pools: None, pools_bound: false, fence, point: 0 };
        d.queue.write(fence, &[0]);
        Ok(d)
    }

    pub fn used(&self) -> u64 {
        self.heap.used()
    }

    /// `vkCreateBuffer` + memory: zero-filled.
    pub fn create_buffer(&mut self, bytes: u64) -> Result<Buffer, Error> {
        let bytes = (bytes + 3) & !3;
        let va = self.heap.alloc(bytes.max(4), SLOT_ALIGN)?;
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
        Ok(self.heap.free(b.va, b.bytes.max(4))?)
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
        let buffer = self.create_buffer(u64::from(pitch) * u64::from(height))?;
        let desc = Image2d { va: buffer.va, width, height, pitch, format };
        let made = desc.header().map_err(Error::from).and_then(|words| {
            let p = self.pools()?;
            let header = take(&mut p.headers)?;
            Ok((p.at + 32 * u64::from(header), words, header))
        });
        match made {
            Ok((at, words, header)) => {
                self.queue.write(at, &words);
                Ok(Image { buffer, desc, header })
            }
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
        self.destroy_buffer(i.buffer)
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
        self.queue.write(b.va + first as u64 * 4, words);
        Ok(())
    }

    pub fn read(&mut self, b: &Buffer, first: usize, out: &mut [u32]) -> Result<(), Error> {
        if (first + out.len()) as u64 * 4 > b.bytes {
            return Err(Error::Bindings);
        }
        self.queue.read(b.va + first as u64 * 4, out);
        Ok(())
    }

    /// `vkCreateComputePipelines` from one SPIR-V compute module.
    pub fn create_pipeline(&mut self, spirv: &[u32]) -> Result<Pipeline, Error> {
        let kernel = sex_bobbin::compile(spirv).map_err(|_| Error::Compile)?;
        self.pipeline_from(kernel)
    }

    /// A pipeline from an already compiled kernel (Bobbin's hand-built tensor tiles).
    pub fn pipeline_from(&mut self, kernel: Kernel) -> Result<Pipeline, Error> {
        let code_bytes = ((kernel.bytes.len() as u64 + 3) & !3) + 256;
        let program = self.heap.alloc(code_bytes, CODE_ALIGN)?;
        let mut words: Vec<u32> = kernel.bytes.chunks(4).map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        }).collect();
        words.resize((code_bytes / 4) as usize, 0);
        self.queue.write(program, &words);
        Ok(Pipeline { kernel, program, code_bytes })
    }

    pub fn destroy_pipeline(&mut self, p: Pipeline) -> Result<(), Error> {
        Ok(self.heap.free(p.program, p.code_bytes)?)
    }

    pub fn commands(&self) -> Commands {
        Commands { words: Vec::new(), transient: Vec::new(), dispatches: 0 }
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
        self.point = self.point.wrapping_add(1);
        let want = FENCE_BASE.wrapping_add(self.point);
        let mut head = [0u32; 32];
        let mut p = Push::new(&mut head);
        if !self.set_up {
            push::compute_setup(&mut p, &self.setup)?;
        }
        if let (Some(pools), false) = (&self.pools, self.pools_bound) {
            push::texture_pools(
                &mut p,
                &push::TexturePools {
                    header_pool: pools.at,
                    headers: HEADERS as u32,
                    sampler_pool: pools.at + 32 * HEADERS as u64,
                    samplers: SAMPLERS as u32,
                },
            )?;
        }
        let head_len = p.len();
        let mut tail = [0u32; 32];
        let mut t = Push::new(&mut tail);
        push::wait_for_idle(&mut t)?;
        push::release_semaphore(&mut t, self.fence, want)?;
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
        let ticket = self.queue.start(at, seg.len() as u32).map_err(Error::Queue)?;
        self.set_up = true;
        self.pools_bound = self.pools.is_some();
        Ok((ticket, want))
    }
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
        let root_va = dev.heap.alloc(sex_bobbin::abi::ROOT_SIZE as u64, SLOT_ALIGN)?;
        self.transient.push((root_va, sex_bobbin::abi::ROOT_SIZE as u64));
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
        self.dispatches += 1;
        Ok(())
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
        let at = |set: u32, binding: u32| sets.get(set as usize).and_then(|s| s.get(binding as usize)).copied();
        let mut root = Root::default();
        for &(set, binding, slot) in &p.kernel.sets {
            let Some(Bound::Buffer(b)) = at(set, binding) else { return Err(Error::Bindings) };
            root.set_buffer(slot, b.va, u32::try_from(b.bytes).map_err(|_| Error::Bindings)?)?;
        }
        let bound = |slot: u32| p.kernel.images.iter().find(|i| i.slot == slot).and_then(|i| at(i.set, i.binding));
        if p.kernel.images.iter().any(|i| {
            i.kind == ImageKind::Storage && matches!(at(i.set, i.binding), Some(Bound::Image(im)) if !im.desc.format.storage())
        }) {
            return Err(Error::Bindings);
        }
        image::bind(
            &p.kernel,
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
        self.launch(dev, p, &mut root, groups)
    }

    /// `vkCmdPipelineBarrier` (compute to compute): later work starts only after
    /// everything before has finished and its writes are visible.
    pub fn barrier(&mut self) -> Result<(), Error> {
        let mut buf = [0u32; 4];
        let mut p = Push::new(&mut buf);
        push::wait_for_idle(&mut p)?;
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
