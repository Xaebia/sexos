// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! NVK v3 / Satin backend adapter: bridges Satin's Vulkan ICD to either:
//! - [`PdxV3Backend`]: the real `sexgpu-nv` service (`PD 53`) via `sex_pdx::nvidia_gpu::v3`
//!   and `ring_v3` on SexOS hardware (`feature = "pdx"`), or
//! - [`SimV3Backend`]: the in-process simulated GA104 (`sim_gpu::SimGpu`) executing
//!   Satin's push buffers, QMDs, copy-engine packets, and Bobbin sm_86 kernels.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::NonNull;

use crate::heap::{DynamicHeap, Error as HeapError, Kind, SlabBacking, SlabDesc, SYSMEM_TOTAL_BYTES, VRAM_TOTAL_BYTES};
use crate::push::{self, Push};
use crate::ring::{self, Channel, Ring, Timeline};
use crate::sim_gpu::SimGpu;

/// NVK v3 wire constants mirrored so Satin compiles both with `sex-pdx` (`cargo`)
/// and standalone (`scripts/satin_host_gate.sh` bare `rustc`).
pub mod wire {
    pub const OP: u64 = 0x4e56_5303;
    pub const VERSION: u64 = 3;
    pub const PIN_MAX_PAGES: u64 = 4096;
    pub const PAGE: u64 = 4096;
    pub const ENGINE_COPY: u64 = 1;
    pub const ENGINE_2D: u64 = 2;
    pub const ENGINE_3D: u64 = 4;
    pub const ENGINE_M2MF: u64 = 8;
    pub const ENGINE_COMPUTE: u64 = 16;
    pub const ENGINE_BIND: u64 = 32;
    pub const VA_USABLE_START: u64 = 0x1_2000_0000;
    pub const VA_USABLE_END: u64 = 1 << 38;
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
const _: () = {
    use sex_pdx::nvidia_gpu::v3;
    assert!(wire::OP == v3::OP);
    assert!(wire::VERSION == v3::VERSION);
    assert!(wire::PIN_MAX_PAGES == v3::PIN_MAX_PAGES);
    assert!(wire::ENGINE_COPY == v3::ENGINE_COPY);
    assert!(wire::ENGINE_COMPUTE == v3::ENGINE_COMPUTE);
    assert!(wire::ENGINE_BIND == v3::ENGINE_BIND);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V3Error {
    Unavailable,
    Busy,
    Lost,
    Denied,
    OutOfMemory,
    Invalid,
    Timeout,
}

impl From<HeapError> for V3Error {
    fn from(e: HeapError) -> Self {
        match e {
            HeapError::OutOfMemory | HeapError::TooFragmented => V3Error::OutOfMemory,
            HeapError::BackingFailed => V3Error::Denied,
            _ => V3Error::Invalid,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DeviceFacts {
    pub vendor_id: u32,
    pub device_id: u32,
    pub chipset: u32,
    pub sm_arch: u32,
    pub sm_count: u32,
    pub device_name: [u8; 256],
    pub vram_bytes: u64,
    pub sysmem_bytes: u64,
    pub va_start: u64,
    pub va_end: u64,
    pub timestamp_period_ns: f32,
    pub simulated: bool,
}

impl DeviceFacts {
    pub fn rtx_3070_laptop(simulated: bool) -> Self {
        let mut device_name = [0u8; 256];
        let src = if simulated {
            b"NVIDIA GeForce RTX 3070 Laptop GPU (Satin Sim GA104)" as &[u8]
        } else {
            b"NVIDIA GeForce RTX 3070 Laptop GPU (Satin)" as &[u8]
        };
        device_name[..src.len()].copy_from_slice(src);
        Self {
            vendor_id: 0x10de,
            device_id: 0x24dd,
            chipset: 0x174,
            sm_arch: 0x86,
            sm_count: 40,
            device_name,
            vram_bytes: VRAM_TOTAL_BYTES,
            sysmem_bytes: SYSMEM_TOTAL_BYTES,
            va_start: wire::VA_USABLE_START,
            va_end: wire::VA_USABLE_END,
            timestamp_period_ns: 1.0,
            simulated,
        }
    }
}

/// Abstract NVK v3 device backend consumed by Satin's Vulkan ICD (`vk_api.rs`).
pub trait V3Backend: SlabBacking {
    fn facts(&self) -> &DeviceFacts;
    fn internal_alloc(&mut self, bytes: u64, align: u64) -> Result<u64, V3Error>;
    fn internal_free(&mut self, gpu_va: u64, bytes: u64);
    fn write_internal_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error>;
    fn read_gpu_u32(&self, gpu_va: u64) -> Option<u32>;
    fn write_gpu_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error>;
    fn submit_push_words(&mut self, words: &[u32]) -> Result<u64, V3Error>;
    fn copy_gpu_bytes(&mut self, src_va: u64, dst_va: u64, bytes: u64) -> Result<u64, V3Error>;
    fn wait_point(&mut self, point: u64, timeout_ns: u64) -> Result<bool, V3Error>;
    fn completed_point(&mut self) -> u64;
    fn timestamp_ns(&mut self) -> Result<u64, V3Error>;
    fn telemetry_vram_used(&self) -> Option<u64>;
    fn internal_heap_used(&self) -> u64;
}

/// Tracks internal staging allocations (`pb_va`, copy `fence_va`) in-flight on GPU
/// points and frees them cleanly as soon as `completed_point >= point`.
#[derive(Default)]
pub struct PendingInternalTracker {
    entries: Vec<(u64, u64, u64)>,
}

impl PendingInternalTracker {
    pub fn push(&mut self, point: u64, gpu_va: u64, bytes: u64) {
        self.entries.push((point, gpu_va, bytes));
    }

    pub fn reclaim(&mut self, completed_point: u64, heap: &mut DynamicHeap) -> usize {
        let mut freed = 0usize;
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].0 <= completed_point {
                let (_, va, bytes) = self.entries.swap_remove(i);
                if heap.free(va, bytes).is_ok() {
                    freed += 1;
                }
            } else {
                i += 1;
            }
        }
        freed
    }

    pub fn latest_point(&self) -> Option<u64> {
        self.entries.iter().map(|e| e.0).max()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

struct OwnedSlabMem {
    id: u32,
    kind: Kind,
    gpu_va: u64,
    size: u64,
    ptr: NonNull<u8>,
    layout: Layout,
}

unsafe impl Send for OwnedSlabMem {}

struct SimChannel {
    gpu: SimGpu,
    gpfifo: Vec<u64>,
    userd: [u32; 64],
    get: u32,
    doorbells: u32,
}

impl Channel for SimChannel {
    fn barrier(&mut self) {}

    fn write_entry(&mut self, slot: u32, entry: u64) {
        self.gpfifo[slot as usize] = entry;
    }

    fn write_userd(&mut self, offset: usize, v: u32) {
        self.userd[offset / 4] = v;
    }

    fn read_userd(&mut self, offset: usize) -> Result<u32, ring::Error> {
        Ok(self.userd[offset / 4])
    }

    fn doorbell(&mut self, token: u32) {
        assert_eq!(token, 0x5341_544e);
        self.doorbells += 1;
        let put = self.userd[ring::USERD_GP_PUT / 4];
        while self.get != put {
            let e = self.gpfifo[self.get as usize];
            let addr = (e & 0xffff_fffc) | (((e >> 32) & 0xff) << 32);
            let words = ((e >> 42) & 0x1f_ffff) as usize;
            let seg: Vec<u32> = (0..words).map(|i| self.gpu.r32(addr + 4 * i as u64)).collect();
            self.gpu.run_push(&seg);
            self.get = (self.get + 1) % self.gpfifo.len() as u32;
            self.userd[ring::USERD_GP_GET / 4] = self.get;
        }
    }
}

/// In-process simulated GA104 NVK v3 backend.
///
/// Executes Satin push buffers, QMDs, copy-engine packets, and Bobbin sm_86
/// kernels on `SimGpu` with real host-mapped slab pointers (`vkMapMemory` writes
/// directly to the GPU-visible VA region).
pub struct SimV3Backend {
    facts: DeviceFacts,
    channel: SimChannel,
    ring: Ring,
    fence: Timeline,
    completed: u64,
    next_point: u64,
    internal_heap: DynamicHeap,
    internal_mem: OwnedSlabMem,
    next_va: u64,
    next_slab_id: u32,
    slabs: Vec<OwnedSlabMem>,
    compute_bound: bool,
    scratch_va: u64,
}

const SIM_INTERNAL_BYTES: u64 = 4 * 1024 * 1024;
const SIM_RING_ENTRIES: u32 = 128;

impl SimV3Backend {
    pub fn new() -> Self {
        let internal_va = wire::VA_USABLE_START;
        let layout = Layout::from_size_align(SIM_INTERNAL_BYTES as usize, 4096).unwrap();
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("SimV3Backend OOM");

        let mut gpu = SimGpu::new();
        gpu.bind_region(internal_va, SIM_INTERNAL_BYTES, ptr.as_ptr());

        let mut internal_heap = DynamicHeap::new(Kind::Sysmem, internal_va, SIM_INTERNAL_BYTES);
        let fence_va = internal_heap.alloc(256, 256).unwrap();
        let scratch_va = internal_heap.alloc(64 * 1024, 64 * 1024).unwrap();

        Self {
            facts: DeviceFacts::rtx_3070_laptop(true),
            channel: SimChannel {
                gpu,
                gpfifo: vec![0; SIM_RING_ENTRIES as usize],
                userd: [0; 64],
                get: 0,
                doorbells: 0,
            },
            ring: Ring::new(SIM_RING_ENTRIES, 0x5341_544e).unwrap(),
            fence: Timeline::new(fence_va),
            completed: 0,
            next_point: 1,
            internal_heap,
            internal_mem: OwnedSlabMem {
                id: 0,
                kind: Kind::Sysmem,
                gpu_va: internal_va,
                size: SIM_INTERNAL_BYTES,
                ptr,
                layout,
            },
            next_va: internal_va + SIM_INTERNAL_BYTES,
            next_slab_id: 1,
            slabs: Vec::new(),
            compute_bound: false,
            scratch_va,
        }
    }

    pub fn stats(&self) -> (u32, u32, u64, u32) {
        (
            self.channel.gpu.launches,
            self.channel.gpu.copies,
            self.channel.gpu.instrs,
            self.channel.doorbells,
        )
    }

    fn ensure_compute_setup(&mut self) -> Result<(), V3Error> {
        if self.compute_bound {
            return Ok(());
        }
        let mut buf = [0u32; 32];
        let mut p = Push::new(&mut buf);
        push::compute_setup(
            &mut p,
            &push::ComputeSetup {
                local_memory: self.scratch_va,
                local_memory_bytes: 64 * 1024,
                local_per_tpc: 0,
                max_sm_count: self.facts.sm_count,
            },
        )
        .map_err(|_| V3Error::Invalid)?;
        let len = p.len();
        self.submit_raw_push(&buf[..len])?;
        self.compute_bound = true;
        Ok(())
    }

    fn submit_raw_push(&mut self, words: &[u32]) -> Result<u64, V3Error> {
        if words.is_empty() {
            return Ok(self.completed);
        }
        let seg_bytes = ((words.len() + 8) * 4) as u64;
        let pb_va = self.internal_heap.alloc(seg_bytes, 256)?;
        let mut full = Vec::with_capacity(words.len() + 6);
        full.extend_from_slice(words);
        let sem_val = self.fence.advance();
        let mut tail = [0u32; 6];
        let mut p = Push::new(&mut tail);
        push::release_semaphore(&mut p, self.fence.address, sem_val).map_err(|_| V3Error::Invalid)?;
        let tlen = p.len();
        full.extend_from_slice(&tail[..tlen]);

        for (i, w) in full.iter().enumerate() {
            self.channel.gpu.w32(pb_va + 4 * i as u64, *w);
        }
        self.ring
            .submit_push(&mut self.channel, pb_va, full.len() as u32)
            .map_err(|_| V3Error::Lost)?;
        let point = self.next_point;
        self.next_point += 1;
        if Timeline::reached(self.channel.gpu.r32(self.fence.address), sem_val) {
            self.completed = point;
        }
        let _ = self.internal_heap.free(pb_va, seg_bytes);
        Ok(point)
    }
}

impl Default for SimV3Backend {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SimV3Backend {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.channel.gpu.unbind_region(s.gpu_va, s.size);
            unsafe { dealloc(s.ptr.as_ptr(), s.layout) };
        }
        self.channel
            .gpu
            .unbind_region(self.internal_mem.gpu_va, self.internal_mem.size);
        unsafe { dealloc(self.internal_mem.ptr.as_ptr(), self.internal_mem.layout) };
    }
}

impl SlabBacking for SimV3Backend {
    fn alloc_slab(&mut self, kind: Kind, bytes: u64) -> Result<SlabDesc, HeapError> {
        let aligned = bytes.div_ceil(4096) * 4096;
        let layout = Layout::from_size_align(aligned as usize, 4096).map_err(|_| HeapError::BadAlign)?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(HeapError::OutOfMemory)?;
        let gpu_va = self.next_va;
        let next_va = gpu_va.checked_add(aligned).ok_or(HeapError::OutOfMemory)?;
        if next_va > wire::VA_USABLE_END {
            unsafe { dealloc(ptr.as_ptr(), layout) };
            return Err(HeapError::OutOfMemory);
        }
        self.next_va = next_va;
        let id = self.next_slab_id;
        self.next_slab_id += 1;
        self.channel.gpu.bind_region(gpu_va, aligned, ptr.as_ptr());
        self.slabs.push(OwnedSlabMem {
            id,
            kind,
            gpu_va,
            size: aligned,
            ptr,
            layout,
        });
        let cpu_ptr = match kind {
            Kind::Vram => None,
            Kind::Sysmem | Kind::VramMapped => Some(ptr.as_ptr()),
        };
        Ok(SlabDesc {
            id,
            kind,
            v3_object: id as u64,
            gpu_va,
            cpu_ptr,
            size: aligned,
        })
    }

    fn free_slab(&mut self, slab: &SlabDesc) -> Result<(), HeapError> {
        let pos = self
            .slabs
            .iter()
            .position(|s| s.id == slab.id)
            .ok_or(HeapError::NotAllocated)?;
        let owned = self.slabs.remove(pos);
        self.channel.gpu.unbind_region(owned.gpu_va, owned.size);
        unsafe { dealloc(owned.ptr.as_ptr(), owned.layout) };
        Ok(())
    }

    fn vram_used(&self) -> Option<u64> {
        Some(
            self.slabs
                .iter()
                .filter(|s| matches!(s.kind, Kind::Vram | Kind::VramMapped))
                .map(|s| s.size)
                .sum(),
        )
    }
}

impl V3Backend for SimV3Backend {
    fn facts(&self) -> &DeviceFacts {
        &self.facts
    }

    fn internal_alloc(&mut self, bytes: u64, align: u64) -> Result<u64, V3Error> {
        Ok(self.internal_heap.alloc(bytes, align)?)
    }

    fn internal_free(&mut self, gpu_va: u64, bytes: u64) {
        let _ = self.internal_heap.free(gpu_va, bytes);
    }

    fn write_internal_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error> {
        for (i, &w) in words.iter().enumerate() {
            self.channel.gpu.w32(gpu_va + 4 * i as u64, w);
        }
        Ok(())
    }

    fn read_gpu_u32(&self, gpu_va: u64) -> Option<u32> {
        Some(self.channel.gpu.r32(gpu_va))
    }

    fn write_gpu_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error> {
        for (i, &w) in words.iter().enumerate() {
            self.channel.gpu.w32(gpu_va + 4 * i as u64, w);
        }
        Ok(())
    }

    fn submit_push_words(&mut self, words: &[u32]) -> Result<u64, V3Error> {
        self.ensure_compute_setup()?;
        self.submit_raw_push(words)
    }

    fn copy_gpu_bytes(&mut self, src_va: u64, dst_va: u64, bytes: u64) -> Result<u64, V3Error> {
        if bytes == 0 {
            return Ok(self.completed);
        }
        let mut last_point = self.completed;
        let mut offset = 0u64;
        while offset < bytes {
            let chunk = (bytes - offset).min(u32::MAX as u64) as u32;
            let fence_va = self.internal_heap.alloc(256, 256)?;
            let pb_va = match self.internal_heap.alloc(256, 256) {
                Ok(v) => v,
                Err(e) => {
                    let _ = self.internal_heap.free(fence_va, 256);
                    return Err(e.into());
                }
            };
            let payload = self.fence.advance();
            let Some(pkt) = push::copy_linear(src_va + offset, dst_va + offset, chunk, fence_va, payload) else {
                let _ = self.internal_heap.free(pb_va, 256);
                let _ = self.internal_heap.free(fence_va, 256);
                return Err(V3Error::Invalid);
            };
            for (i, &w) in pkt.iter().enumerate() {
                self.channel.gpu.w32(pb_va + 4 * i as u64, w);
            }
            if self.ring.submit_push(&mut self.channel, pb_va, pkt.len() as u32).is_err() {
                let _ = self.internal_heap.free(pb_va, 256);
                let _ = self.internal_heap.free(fence_va, 256);
                return Err(V3Error::Lost);
            }
            let point = self.next_point;
            self.next_point += 1;
            if self.channel.gpu.r32(fence_va) == payload {
                self.completed = point;
            }
            last_point = point;
            let _ = self.internal_heap.free(pb_va, 256);
            let _ = self.internal_heap.free(fence_va, 256);
            offset += chunk as u64;
        }
        Ok(last_point)
    }

    fn wait_point(&mut self, point: u64, _timeout_ns: u64) -> Result<bool, V3Error> {
        Ok(self.completed >= point)
    }

    fn completed_point(&mut self) -> u64 {
        self.completed
    }

    fn timestamp_ns(&mut self) -> Result<u64, V3Error> {
        Ok(self.channel.gpu.clock_ns)
    }

    fn telemetry_vram_used(&self) -> Option<u64> {
        self.vram_used()
    }

    fn internal_heap_used(&self) -> u64 {
        self.internal_heap.used()
    }
}

/// Real SexOS NVK v3 backend (`sex_pdx::nvidia_gpu::v3` + `ring_v3` + `dma_lend`).
#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
pub struct PdxV3Backend {
    facts: DeviceFacts,
    epoch: u64,
    exec_ctx: u64,
    exec_ring: *mut sex_pdx::nvidia_gpu::ring_v3::Ring,
    exec_status: *const sex_pdx::nvidia_gpu::ring_v3::Status,
    bind_ctx: u64,
    bind_ring: *mut sex_pdx::nvidia_gpu::ring_v3::Ring,
    bind_status: *const sex_pdx::nvidia_gpu::ring_v3::Status,
    next_point: u64,
    bind_point: u64,
    next_va: u64,
    next_slab_id: u32,
    internal_va: u64,
    internal_obj: u64,
    internal_cpu: *mut u8,
    internal_layout: Layout,
    internal_heap: DynamicHeap,
    pending_internal: PendingInternalTracker,
    slabs: Vec<PdxSlabRecord>,
    compute_bound: bool,
    scratch_va: u64,
    closed: bool,
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
struct PdxChunk {
    v3_object: u64,
    gpu_va: u64,
    bytes: u64,
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
struct PdxSlabRecord {
    id: u32,
    kind: Kind,
    chunks: Vec<PdxChunk>,
    gpu_va: u64,
    cpu_ptr: Option<*mut u8>,
    size: u64,
    layout: Option<Layout>,
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
unsafe impl Send for PdxV3Backend {}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
impl PdxV3Backend {
    /// Lightweight probe (`Open -> Telemetry -> Close`) without allocating staging or contexts.
    #[cfg(target_arch = "x86_64")]
    pub fn probe_facts() -> Option<DeviceFacts> {
        use sex_pdx::nvidia_gpu::v3;
        let epoch = Self::rpc(v3::Call::Open).ok()?;
        let mut facts = DeviceFacts::rtx_3070_laptop(false);
        if let Ok(word) = Self::rpc(v3::Call::Telemetry { epoch }) {
            if let Some(t) = v3::Telemetry::unpack(word) {
                if t.vram_total_mib > 0 {
                    facts.vram_bytes = u64::from(t.vram_total_mib) << 20;
                }
            }
        }
        let _ = Self::rpc(v3::Call::Close { epoch });
        Some(facts)
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn probe_facts() -> Option<DeviceFacts> {
        None
    }

    /// Attempt to open a real NVK v3 session with `sexgpu-nv` (`PD 53`).
    #[cfg(target_arch = "x86_64")]
    pub fn open() -> Result<Self, V3Error> {
        use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3};
        let epoch = Self::rpc(v3::Call::Open)?;
        let exec_ctx = match Self::rpc(v3::Call::CtxCreate {
            epoch,
            engines: v3::ENGINE_COMPUTE | v3::ENGINE_COPY,
        }) {
            Ok(c) => c,
            Err(e) => {
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };
        let exec_ring = match Self::rpc(v3::Call::CtxPage {
            context: exec_ctx,
            which: v3::PAGE_RING,
        }) {
            Ok(a) => a as *mut ring::Ring,
            Err(e) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };
        let exec_status = match Self::rpc(v3::Call::CtxPage {
            context: exec_ctx,
            which: v3::PAGE_STATUS,
        }) {
            Ok(a) => a as *const ring::Status,
            Err(e) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };

        let bind_ctx = match Self::rpc(v3::Call::CtxCreate {
            epoch,
            engines: v3::ENGINE_BIND,
        }) {
            Ok(c) => c,
            Err(e) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };
        let bind_ring = match Self::rpc(v3::Call::CtxPage {
            context: bind_ctx,
            which: v3::PAGE_RING,
        }) {
            Ok(a) => a as *mut ring::Ring,
            Err(e) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };
        let bind_status = match Self::rpc(v3::Call::CtxPage {
            context: bind_ctx,
            which: v3::PAGE_STATUS,
        }) {
            Ok(a) => a as *const ring::Status,
            Err(e) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };

        let mut facts = DeviceFacts::rtx_3070_laptop(false);
        if let Ok(word) = Self::rpc(v3::Call::Telemetry { epoch }) {
            if let Some(t) = v3::Telemetry::unpack(word) {
                if t.vram_total_mib > 0 {
                    facts.vram_bytes = u64::from(t.vram_total_mib) << 20;
                }
            }
        }

        // Allocate and bind a 4 MiB internal staging slab for push buffers/QMDs/programs.
        let stage_pages = 1024u64;
        let stage_bytes = stage_pages * wire::PAGE;
        let layout = match Layout::from_size_align(stage_bytes as usize, 4096) {
            Ok(l) => l,
            Err(_) => {
                let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(V3Error::OutOfMemory);
            }
        };
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
            let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
            let _ = Self::rpc(v3::Call::Close { epoch });
            return Err(V3Error::OutOfMemory);
        };
        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
        if sex_pdx::dma_lend::offer_to(sex_pdx::nvidia_gpu::GPU_PD, ptr.as_ptr() as u64, stage_bytes, access).is_err() {
            unsafe { dealloc(ptr.as_ptr(), layout) };
            let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
            let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
            let _ = Self::rpc(v3::Call::Close { epoch });
            return Err(V3Error::Denied);
        }
        let internal_obj = match Self::rpc(v3::Call::MemPin {
            epoch,
            address: ptr.as_ptr() as u64,
            pages: stage_pages,
        }) {
            Ok(o) => o,
            Err(e) => {
                unsafe { dealloc(ptr.as_ptr(), layout) };
                let _ = Self::rpc(v3::Call::CtxDestroy { context: bind_ctx });
                let _ = Self::rpc(v3::Call::CtxDestroy { context: exec_ctx });
                let _ = Self::rpc(v3::Call::Close { epoch });
                return Err(e);
            }
        };

        let internal_va = facts.va_start;
        let mut backend = Self {
            facts,
            epoch,
            exec_ctx,
            exec_ring,
            exec_status,
            bind_ctx,
            bind_ring,
            bind_status,
            next_point: 1,
            bind_point: 1,
            next_va: internal_va + stage_bytes,
            next_slab_id: 1,
            internal_va,
            internal_obj,
            internal_cpu: ptr.as_ptr(),
            internal_layout: layout,
            internal_heap: DynamicHeap::new(Kind::Sysmem, internal_va, stage_bytes),
            pending_internal: PendingInternalTracker::default(),
            slabs: Vec::new(),
            compute_bound: false,
            scratch_va: 0,
            closed: false,
        };
        backend.bind_object(internal_va, internal_obj, stage_bytes)?;
        backend.scratch_va = backend.internal_heap.alloc(64 * 1024, 64 * 1024)?;
        Ok(backend)
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn open() -> Result<Self, V3Error> {
        Err(V3Error::Unavailable)
    }

    #[cfg(target_arch = "x86_64")]
    fn rpc(call: sex_pdx::nvidia_gpu::v3::Call) -> Result<u64, V3Error> {
        use sex_pdx::nvidia_gpu::{v3, GPU_PD, SWEEP_SLOT};
        let w = call.wire();
        let deadline = sex_pdx::get_ticks().saturating_add(4000);
        let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
            .map_err(|_| V3Error::Unavailable)?;
        loop {
            if let Some(m) = cur {
                if m.type_id == 1 && m.caller_pd == GPU_PD {
                    return match m.arg0 {
                        v if !v3::is_error(v) => Ok(v),
                        v3::BUSY => Err(V3Error::Busy),
                        v3::LOST | v3::STALE => Err(V3Error::Lost),
                        v3::DENIED => Err(V3Error::Denied),
                        _ => Err(V3Error::Invalid),
                    };
                }
            }
            if sex_pdx::get_ticks() > deadline {
                return Err(V3Error::Timeout);
            }
            cur = sex_pdx::pdx_try_listen_raw(0);
            if cur.is_none() {
                sex_pdx::sys_yield();
            }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn rpc(_call: sex_pdx::nvidia_gpu::v3::Call) -> Result<u64, V3Error> {
        Err(V3Error::Unavailable)
    }

    fn submit_ring(
        ring_ptr: *mut sex_pdx::nvidia_gpu::ring_v3::Ring,
        status_ptr: *const sex_pdx::nvidia_gpu::ring_v3::Status,
        ctx: u64,
        records: &[sex_pdx::nvidia_gpu::ring_v3::Record],
        point: u64,
    ) -> Result<(), V3Error> {
        use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3};
        unsafe {
            let tail = core::ptr::addr_of!((*ring_ptr).tail).read_volatile();
            for (i, r) in records.iter().enumerate() {
                core::ptr::addr_of_mut!((*ring_ptr).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*r);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::addr_of_mut!((*ring_ptr).tail).write_volatile(tail.wrapping_add(records.len() as u32));
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            let awake = core::ptr::addr_of!((*status_ptr).awake).read_volatile();
            if awake == 0 {
                Self::rpc(v3::Call::Kick { context: ctx })?;
            }
            for _ in 0..32 {
                let completed = core::ptr::addr_of!((*status_ptr).completed).read_volatile();
                if completed >= point {
                    return Ok(());
                }
                let ans = Self::rpc(v3::Call::WaitPoint { context: ctx, point })?;
                if ans == v3::WAIT_DONE {
                    return Ok(());
                }
            }
        }
        Err(V3Error::Timeout)
    }

    fn bind_object(&mut self, va: u64, object: u64, bytes: u64) -> Result<(), V3Error> {
        use sex_pdx::nvidia_gpu::ring_v3 as ring;
        let p = self.bind_point;
        self.bind_point += 1;
        let bind = ring::Record { op: ring::OP_BIND, flags: 0, w: [va, object, 0, bytes, 0, 0, 0] };
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [p, 0, 0, 0, 0, 0, 0] };
        Self::submit_ring(self.bind_ring, self.bind_status, self.bind_ctx, &[bind, seal], p)
    }

    fn unbind_va(&mut self, va: u64, bytes: u64) -> Result<(), V3Error> {
        use sex_pdx::nvidia_gpu::ring_v3 as ring;
        let p = self.bind_point;
        self.bind_point += 1;
        let unbind = ring::Record { op: ring::OP_UNBIND, flags: 0, w: [va, 0, 0, bytes, 0, 0, 0] };
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [p, 0, 0, 0, 0, 0, 0] };
        Self::submit_ring(self.bind_ring, self.bind_status, self.bind_ctx, &[unbind, seal], p)
    }

    fn ensure_compute_setup(&mut self) -> Result<(), V3Error> {
        if self.compute_bound {
            return Ok(());
        }
        let mut buf = [0u32; 32];
        let mut p = Push::new(&mut buf);
        push::compute_setup(
            &mut p,
            &push::ComputeSetup {
                local_memory: self.scratch_va,
                local_memory_bytes: 64 * 1024,
                local_per_tpc: 0,
                max_sm_count: self.facts.sm_count,
            },
        )
        .map_err(|_| V3Error::Invalid)?;
        let len = p.len();
        let pt = self.submit_push_words_raw(&buf[..len])?;
        let _ = self.wait_point(pt, u64::MAX)?;
        self.compute_bound = true;
        Ok(())
    }

    fn reclaim_retired_internal(&mut self) {
        let done = self.completed_point();
        self.pending_internal.reclaim(done, &mut self.internal_heap);
    }

    fn alloc_internal_with_reclaim(&mut self, bytes: u64, align: u64) -> Result<u64, V3Error> {
        self.reclaim_retired_internal();
        if let Ok(va) = self.internal_heap.alloc(bytes, align) {
            return Ok(va);
        }
        if let Some(wait_pt) = self.pending_internal.latest_point() {
            let _ = self.wait_point(wait_pt, u64::MAX);
            self.reclaim_retired_internal();
        }
        Ok(self.internal_heap.alloc(bytes, align)?)
    }

    fn submit_push_words_raw(&mut self, words: &[u32]) -> Result<u64, V3Error> {
        use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3};
        let bytes = (words.len() * 4) as u64;
        let pb_va = self.alloc_internal_with_reclaim(bytes, 256)?;
        if let Err(e) = self.write_internal_u32(pb_va, words) {
            let _ = self.internal_heap.free(pb_va, bytes);
            return Err(e);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let p = self.next_point;
        self.next_point += 1;
        let exec = ring::Record { op: ring::OP_EXEC, flags: 0, w: [pb_va, bytes, 0, 0, 0, 0, 0] };
        let seal = ring::Record { op: ring::OP_SEAL, flags: 0, w: [p, 0, 0, 0, 0, 0, 0] };
        unsafe {
            let tail = core::ptr::addr_of!((*self.exec_ring).tail).read_volatile();
            core::ptr::addr_of_mut!((*self.exec_ring).records[tail as usize % ring::RECORDS]).write_volatile(exec);
            core::ptr::addr_of_mut!((*self.exec_ring).records[(tail as usize + 1) % ring::RECORDS]).write_volatile(seal);
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::addr_of_mut!((*self.exec_ring).tail).write_volatile(tail.wrapping_add(2));
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            if core::ptr::addr_of!((*self.exec_status).awake).read_volatile() == 0 {
                if let Err(e) = Self::rpc(v3::Call::Kick { context: self.exec_ctx }) {
                    let _ = self.internal_heap.free(pb_va, bytes);
                    return Err(e);
                }
            }
        }
        self.pending_internal.push(p, pb_va, bytes);
        self.reclaim_retired_internal();
        Ok(p)
    }
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
impl SlabBacking for PdxV3Backend {
    fn alloc_slab(&mut self, kind: Kind, bytes: u64) -> Result<SlabDesc, HeapError> {
        use sex_pdx::nvidia_gpu::v3;
        let total_pages = bytes.div_ceil(wire::PAGE).max(1);
        let aligned = total_pages.checked_mul(wire::PAGE).ok_or(HeapError::OutOfMemory)?;
        let gpu_va = self.next_va;
        let next_va = gpu_va.checked_add(aligned).ok_or(HeapError::OutOfMemory)?;
        if next_va > self.facts.va_end {
            return Err(HeapError::OutOfMemory);
        }

        let (cpu_ptr, layout) = match kind {
            Kind::Vram => (None, None),
            Kind::Sysmem | Kind::VramMapped => {
                let layout = Layout::from_size_align(aligned as usize, 4096).map_err(|_| HeapError::BadAlign)?;
                let raw = unsafe { alloc_zeroed(layout) };
                let Some(ptr) = NonNull::new(raw) else {
                    return Err(HeapError::OutOfMemory);
                };
                (Some(ptr.as_ptr()), Some(layout))
            }
        };

        let mut chunks: Vec<PdxChunk> = Vec::new();
        let rollback = |this: &mut Self, built: Vec<PdxChunk>, cpu_ptr: Option<*mut u8>, layout: Option<Layout>| {
            for ch in built {
                let _ = this.unbind_va(ch.gpu_va, ch.bytes);
                match kind {
                    Kind::Vram => {
                        let _ = Self::rpc(v3::Call::VramFree { epoch: this.epoch, object: ch.v3_object });
                    }
                    Kind::Sysmem | Kind::VramMapped => {
                        let _ = Self::rpc(v3::Call::MemUnpin { epoch: this.epoch, object: ch.v3_object });
                    }
                }
            }
            if let (Some(p), Some(l)) = (cpu_ptr, layout) {
                unsafe { dealloc(p, l) };
            }
        };

        let mut page_off = 0u64;
        while page_off < total_pages {
            let chunk_pages = (total_pages - page_off).min(v3::PIN_MAX_PAGES);
            let byte_off = page_off * wire::PAGE;
            let chunk_bytes = chunk_pages * wire::PAGE;
            let chunk_va = gpu_va + byte_off;

            let obj = match kind {
                Kind::Vram => match Self::rpc(v3::Call::VramAlloc { epoch: self.epoch, pages: chunk_pages }) {
                    Ok(o) => o,
                    Err(_) => {
                        rollback(self, chunks, cpu_ptr, layout);
                        return Err(HeapError::BackingFailed);
                    }
                },
                Kind::Sysmem | Kind::VramMapped => {
                    let ptr = cpu_ptr.unwrap();
                    let chunk_cpu = unsafe { ptr.add(byte_off as usize) } as u64;
                    #[cfg(target_arch = "x86_64")]
                    {
                        let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
                        if sex_pdx::dma_lend::offer_to(
                            sex_pdx::nvidia_gpu::GPU_PD,
                            chunk_cpu,
                            chunk_bytes,
                            access,
                        )
                        .is_err()
                        {
                            rollback(self, chunks, cpu_ptr, layout);
                            return Err(HeapError::BackingFailed);
                        }
                    }
                    match Self::rpc(v3::Call::MemPin {
                        epoch: self.epoch,
                        address: chunk_cpu,
                        pages: chunk_pages,
                    }) {
                        Ok(o) => o,
                        Err(_) => {
                            rollback(self, chunks, cpu_ptr, layout);
                            return Err(HeapError::BackingFailed);
                        }
                    }
                }
            };

            if self.bind_object(chunk_va, obj, chunk_bytes).is_err() {
                match kind {
                    Kind::Vram => {
                        let _ = Self::rpc(v3::Call::VramFree { epoch: self.epoch, object: obj });
                    }
                    Kind::Sysmem | Kind::VramMapped => {
                        let _ = Self::rpc(v3::Call::MemUnpin { epoch: self.epoch, object: obj });
                    }
                }
                rollback(self, chunks, cpu_ptr, layout);
                return Err(HeapError::BackingFailed);
            }

            chunks.push(PdxChunk {
                v3_object: obj,
                gpu_va: chunk_va,
                bytes: chunk_bytes,
            });
            page_off += chunk_pages;
        }

        let primary_obj = chunks.first().map_or(0, |c| c.v3_object);
        self.next_va = next_va;
        let id = self.next_slab_id;
        self.next_slab_id += 1;
        self.slabs.push(PdxSlabRecord {
            id,
            kind,
            chunks,
            gpu_va,
            cpu_ptr,
            size: aligned,
            layout,
        });
        Ok(SlabDesc {
            id,
            kind,
            v3_object: primary_obj,
            gpu_va,
            cpu_ptr,
            size: aligned,
        })
    }

    fn free_slab(&mut self, slab: &SlabDesc) -> Result<(), HeapError> {
        use sex_pdx::nvidia_gpu::v3;
        let pos = self
            .slabs
            .iter()
            .position(|s| s.id == slab.id)
            .ok_or(HeapError::NotAllocated)?;
        let rec = self.slabs.remove(pos);
        for ch in rec.chunks {
            let _ = self.unbind_va(ch.gpu_va, ch.bytes);
            match rec.kind {
                Kind::Vram => {
                    let _ = Self::rpc(v3::Call::VramFree { epoch: self.epoch, object: ch.v3_object });
                }
                Kind::Sysmem | Kind::VramMapped => {
                    let _ = Self::rpc(v3::Call::MemUnpin { epoch: self.epoch, object: ch.v3_object });
                }
            }
        }
        if let (Some(p), Some(l)) = (rec.cpu_ptr, rec.layout) {
            unsafe { dealloc(p, l) };
        }
        Ok(())
    }

    fn vram_used(&self) -> Option<u64> {
        use sex_pdx::nvidia_gpu::v3;
        Self::rpc(v3::Call::VramUsed { epoch: self.epoch }).ok()
    }
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
impl V3Backend for PdxV3Backend {
    fn facts(&self) -> &DeviceFacts {
        &self.facts
    }

    fn internal_alloc(&mut self, bytes: u64, align: u64) -> Result<u64, V3Error> {
        self.alloc_internal_with_reclaim(bytes, align)
    }

    fn internal_free(&mut self, gpu_va: u64, bytes: u64) {
        let _ = self.internal_heap.free(gpu_va, bytes);
    }

    fn write_internal_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error> {
        if gpu_va < self.internal_va
            || gpu_va + (words.len() as u64) * 4 > self.internal_va + self.internal_heap.size
        {
            return Err(V3Error::Invalid);
        }
        let off = (gpu_va - self.internal_va) as usize;
        unsafe {
            let dst = self.internal_cpu.add(off) as *mut u32;
            for (i, &w) in words.iter().enumerate() {
                dst.add(i).write_volatile(w);
            }
        }
        Ok(())
    }

    fn read_gpu_u32(&self, gpu_va: u64) -> Option<u32> {
        for s in &self.slabs {
            if gpu_va >= s.gpu_va && gpu_va + 4 <= s.gpu_va + s.size {
                let p = s.cpu_ptr?;
                let off = (gpu_va - s.gpu_va) as usize;
                return Some(unsafe { (p.add(off) as *const u32).read_volatile() });
            }
        }
        None
    }

    fn write_gpu_u32(&mut self, gpu_va: u64, words: &[u32]) -> Result<(), V3Error> {
        for s in &self.slabs {
            if gpu_va >= s.gpu_va && gpu_va + (words.len() as u64) * 4 <= s.gpu_va + s.size {
                let Some(p) = s.cpu_ptr else { return Err(V3Error::Denied) };
                let off = (gpu_va - s.gpu_va) as usize;
                unsafe {
                    let dst = p.add(off) as *mut u32;
                    for (i, &w) in words.iter().enumerate() {
                        dst.add(i).write_volatile(w);
                    }
                }
                return Ok(());
            }
        }
        Err(V3Error::Invalid)
    }

    fn submit_push_words(&mut self, words: &[u32]) -> Result<u64, V3Error> {
        self.ensure_compute_setup()?;
        self.submit_push_words_raw(words)
    }

    fn copy_gpu_bytes(&mut self, src_va: u64, dst_va: u64, bytes: u64) -> Result<u64, V3Error> {
        if bytes == 0 {
            return Ok(self.completed_point());
        }
        let mut last = self.completed_point();
        let mut off = 0u64;
        while off < bytes {
            let chunk = (bytes - off).min(u32::MAX as u64) as u32;
            let fence_va = self.alloc_internal_with_reclaim(256, 256)?;
            let Some(pkt) = push::copy_linear(src_va + off, dst_va + off, chunk, fence_va, 1) else {
                let _ = self.internal_heap.free(fence_va, 256);
                return Err(V3Error::Invalid);
            };
            match self.submit_push_words_raw(&pkt) {
                Ok(pt) => {
                    self.pending_internal.push(pt, fence_va, 256);
                    last = pt;
                }
                Err(e) => {
                    let _ = self.internal_heap.free(fence_va, 256);
                    return Err(e);
                }
            }
            off += chunk as u64;
        }
        self.reclaim_retired_internal();
        Ok(last)
    }

    fn wait_point(&mut self, point: u64, _timeout_ns: u64) -> Result<bool, V3Error> {
        use sex_pdx::nvidia_gpu::v3;
        if point == 0 || self.completed_point() >= point {
            self.reclaim_retired_internal();
            return Ok(true);
        }
        for _ in 0..4096 {
            let ans = Self::rpc(v3::Call::WaitPoint {
                context: self.exec_ctx,
                point,
            })?;
            if ans == v3::WAIT_DONE || self.completed_point() >= point {
                self.reclaim_retired_internal();
                return Ok(true);
            }
        }
        self.reclaim_retired_internal();
        Ok(self.completed_point() >= point)
    }

    fn completed_point(&mut self) -> u64 {
        unsafe { core::ptr::addr_of!((*self.exec_status).completed).read_volatile() }
    }

    fn timestamp_ns(&mut self) -> Result<u64, V3Error> {
        use sex_pdx::nvidia_gpu::v3;
        Self::rpc(v3::Call::Timestamp { epoch: self.epoch })
    }

    fn telemetry_vram_used(&self) -> Option<u64> {
        self.vram_used()
    }

    fn internal_heap_used(&self) -> u64 {
        self.internal_heap.used()
    }
}

#[cfg(all(feature = "pdx", target_arch = "x86_64"))]
impl Drop for PdxV3Backend {
    fn drop(&mut self) {
        use sex_pdx::nvidia_gpu::v3;
        if self.closed {
            return;
        }
        self.closed = true;
        let slabs = core::mem::take(&mut self.slabs);
        for rec in slabs {
            for ch in rec.chunks {
                let _ = self.unbind_va(ch.gpu_va, ch.bytes);
                match rec.kind {
                    Kind::Vram => {
                        let _ = Self::rpc(v3::Call::VramFree { epoch: self.epoch, object: ch.v3_object });
                    }
                    Kind::Sysmem | Kind::VramMapped => {
                        let _ = Self::rpc(v3::Call::MemUnpin { epoch: self.epoch, object: ch.v3_object });
                    }
                }
            }
            if let (Some(p), Some(l)) = (rec.cpu_ptr, rec.layout) {
                unsafe { dealloc(p, l) };
            }
        }
        let _ = self.unbind_va(self.internal_va, self.internal_heap.size);
        let _ = Self::rpc(v3::Call::MemUnpin {
            epoch: self.epoch,
            object: self.internal_obj,
        });
        unsafe { dealloc(self.internal_cpu, self.internal_layout) };
        let _ = Self::rpc(v3::Call::CtxDestroy { context: self.exec_ctx });
        let _ = Self::rpc(v3::Call::CtxDestroy { context: self.bind_ctx });
        let _ = Self::rpc(v3::Call::Close { epoch: self.epoch });
    }
}
