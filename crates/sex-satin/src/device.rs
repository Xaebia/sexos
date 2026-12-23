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
//! `vkCmdPipelineBarrier` = [`Commands::barrier`] (dispatches recorded back to back are
//! also separated by one, so a later dispatch always sees an earlier one's writes),
//! `vkQueueSubmit` + `vkWaitForFences` = [`Device::submit`], or [`Device::start`] and
//! [`Device::finish`] apart.

use alloc::vec::Vec;

use crate::dispatch::{self, Slots};
use crate::heap::{self, Heap, Kind};
use crate::push::{self, ComputeSetup, Push};
use crate::root::{self, Root};
use sex_bobbin::Kernel;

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
        let mut d = Device { queue, heap, setup, set_up: false, fence, point: 0 };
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
        let root_va = dev.heap.alloc(sex_bobbin::abi::ROOT_SIZE as u64, SLOT_ALIGN)?;
        self.transient.push((root_va, sex_bobbin::abi::ROOT_SIZE as u64));
        let qmd_va = dev.heap.alloc(QMD_BYTES, SLOT_ALIGN)?;
        self.transient.push((qmd_va, QMD_BYTES));
        if self.dispatches > 0 {
            self.barrier()?;
        }
        // Root table + QMD (+ setup) words fit in 512; grow the buffer as needed.
        let mut buf = [0u32; 512];
        let mut pb = Push::new(&mut buf);
        dispatch::record(&mut pb, &p.kernel, &mut root, Slots { program: p.program, root: root_va, qmd: qmd_va }, groups, None)?;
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
        let mut slots: Vec<Option<&Buffer>> = Vec::new();
        for &(set, binding, slot) in &p.kernel.sets {
            let b = *sets.get(set as usize).and_then(|s| s.get(binding as usize)).ok_or(Error::Bindings)?;
            if slots.len() <= slot as usize {
                slots.resize(slot as usize + 1, None);
            }
            slots[slot as usize] = Some(b);
        }
        // Slots the kernel never reads still need a valid (aligned) entry.
        let fill = slots.iter().flatten().next().copied();
        let mut flat: Vec<&Buffer> = Vec::with_capacity(slots.len());
        for s in &slots {
            flat.push(s.or(fill).ok_or(Error::Bindings)?);
        }
        self.dispatch(dev, p, &flat, push_words, groups)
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
