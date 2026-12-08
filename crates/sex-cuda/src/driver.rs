// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Native SexOS CUDA Driver / Runtime API (`no_std` + `alloc`).
//!
//! Backed directly by [`sex_gpu_nv::runtime_stack::GpuRuntimeStack`],
//! [`sex_gpu_nv::vram_alloc::VramAllocator`], and zero-syscall per-stream
//! [`sex_gpu_nv::userd_ring::UserdRing`] doorbells on NVIDIA Ampere GA104
//! (RTX 3070 Laptop GPU, SM 86).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use sex_gpu_nv::runtime_stack::{
    doorbell_token_for_channel, CloseSummary, GpuRuntimeStack, RuntimeStackError,
    DEFAULT_CLIENT_GPFIFO_ENTRIES,
};
use sex_gpu_nv::tsg_preempt::{PowerState, PowerTransition, PreemptClass};
use sex_gpu_nv::userd_ring::{DoorbellCommit, DoorbellTransport, GpEntry, RingError, UserdRing};
use sex_gpu_nv::vram_alloc::{VramError, PAGE_2M, PAGE_64K, RTX_3070_VRAM_BYTES};
use sex_satin::push::{self, Push, SUBC_COMPUTE, SUBC_COPY};

/// NVIDIA Ampere Compute class (`AMPERE_COMPUTE_B`).
pub const AMPERE_COMPUTE_B: u32 = push::AMPERE_COMPUTE_B;
/// NVIDIA Ampere Copy Engine class (`AMPERE_DMA_COPY_B`).
pub const AMPERE_DMA_COPY_B: u32 = push::AMPERE_DMA_COPY_B;

/// RTX 3070 Laptop GPU (GA104) SM architecture major version (SM 8.6).
pub const GA104_COMPUTE_CAP_MAJOR: u64 = 8;
/// RTX 3070 Laptop GPU (GA104) SM architecture minor version (SM 8.6).
pub const GA104_COMPUTE_CAP_MINOR: u64 = 6;
/// Number of Streaming Multiprocessors on RTX 3070 Laptop (GA104).
pub const GA104_SM_COUNT: u64 = 46;
/// Number of Texture Processing Clusters on RTX 3070 Laptop (GA104).
pub const GA104_TPC_COUNT: u64 = 20;
/// Total physical GDDR6 VRAM on RTX 3070 Laptop (8 GiB).
pub const GA104_VRAM_BYTES: u64 = RTX_3070_VRAM_BYTES;
/// Hardware SIMD warp width on NVIDIA Ampere.
pub const GA104_WARP_SIZE: u64 = 32;
/// Maximum threads per thread block (CTA) on SM 86.
pub const GA104_MAX_THREADS_PER_BLOCK: u64 = 1024;
/// Default maximum static + dynamic shared memory per block on SM 86 (48 KiB).
pub const GA104_MAX_SHARED_MEM_PER_BLOCK: u64 = 48 * 1024;
/// Opt-in maximum dynamic shared memory per block on SM 86 (100 KiB).
pub const GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN: u64 = 100 * 1024;

/// Maximum block dimensions on SM 86.
pub const GA104_MAX_BLOCK_DIM_X: u32 = 1024;
pub const GA104_MAX_BLOCK_DIM_Y: u32 = 1024;
pub const GA104_MAX_BLOCK_DIM_Z: u32 = 64;

/// Maximum grid dimensions on SM 86.
pub const GA104_MAX_GRID_DIM_X: u32 = 0x7FFF_FFFF;
pub const GA104_MAX_GRID_DIM_Y: u32 = 65_535;
pub const GA104_MAX_GRID_DIM_Z: u32 = 65_535;

/// Exclusive 40-bit GPU VA ceiling for GPFIFO / QMD addresses.
const GPU_VA_40_LIMIT: u64 = 1u64 << 40;
/// Per-stream pushbuffer staging capacity in 32-bit dwords (64 KiB = 16,384 dwords).
const STREAM_PUSHBUF_DWORDS: usize = 16 * 1024;
/// Base GPU virtual address reserved for per-stream pushbuffer arenas (1 GiB mark).
const STREAM_PUSHBUF_VA_BASE: u64 = 0x0000_0040_0000_0000;
/// Stride per stream pushbuffer + fence VA window (1 MiB).
const STREAM_VA_STRIDE: u64 = 1 << 20;
/// Offset of the 4-byte stream completion fence within a stream's VA window.
const STREAM_FENCE_VA_OFFSET: u64 = 0x0008_0000;

/// CUDA device ordinal handle (device `0` = GA104 RTX 3070 Laptop GPU).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CuDevice(pub u32);

/// Opaque handle to a CUDA context backed by a `GpuRuntimeStack` client TSG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CuContextHandle(pub u32);

/// Opaque handle to a CUDA stream backed by a zero-syscall `UserdRing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CuStreamHandle(pub u32);

/// Physical/GPU device pointer inside 8 GiB GDDR6 VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CuDevicePtr(pub u64);

impl CuDevicePtr {
    /// Raw 64-bit GPU address.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Offset this device pointer by `delta` bytes with overflow checking.
    pub const fn checked_add(self, delta: u64) -> Option<Self> {
        match self.0.checked_add(delta) {
            Some(addr) => Some(Self(addr)),
            None => None,
        }
    }
}

/// 3D grid or thread-block dimensions (`dim3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    /// Construct a 3D dimension triple.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Construct a 1D dimension (`y = 1, z = 1`).
    pub const fn linear(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// Checked total element count (`x * y * z`).
    pub const fn total(self) -> Option<u64> {
        let Some(xy) = (self.x as u64).checked_mul(self.y as u64) else {
            return None;
        };
        xy.checked_mul(self.z as u64)
    }
}

/// Device attributes queried via [`CudaDriver::cu_device_get_attribute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuDeviceAttribute {
    ComputeCapabilityMajor,
    ComputeCapabilityMinor,
    MultiprocessorCount,
    TpcCount,
    TotalMemoryBytes,
    WarpSize,
    MaxThreadsPerBlock,
    MaxBlockDimX,
    MaxBlockDimY,
    MaxBlockDimZ,
    MaxGridDimX,
    MaxGridDimY,
    MaxGridDimZ,
    MaxSharedMemoryPerBlock,
    MaxSharedMemoryPerBlockOptin,
    AsyncEngineCount,
    ConcurrentKernels,
    CanMapHostMemory,
    UnifiedAddressing,
}

/// Stream creation flags for [`CudaDriver::cu_stream_create`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuStreamFlags {
    /// Default stream behavior.
    Default,
    /// Non-blocking stream that does not implicitly synchronize with stream 0.
    NonBlocking,
}

/// Direction of an asynchronous `AMPERE_DMA_COPY_B` (`0xC7B5`) memory transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
}

/// Errors returned by [`CudaDriver`] and [`crate::tensor_pool::TensorSlabPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuError {
    /// `cu_init` has not been called yet.
    NotInitialized,
    /// Unknown device ordinal (only device `0` exists on single-dGPU GA104).
    InvalidDevice(u32),
    /// Context handle does not refer to an active CUDA context.
    InvalidContext(CuContextHandle),
    /// Stream handle does not refer to an active CUDA stream.
    InvalidStream(CuStreamHandle),
    /// Invalid argument value or alignment.
    InvalidValue(&'static str),
    /// Insufficient GDDR6 VRAM to satisfy the allocation.
    OutOfMemory { requested: u64, free_bytes: u64 },
    /// Pointer does not belong to a live allocation in this context.
    InvalidPointer(u64),
    /// Launch parameters exceed SM 86 hardware limits (threads, grid, or shared memory).
    LaunchOutOfResources(&'static str),
    /// Underlying `GpuRuntimeStack` error.
    Runtime(RuntimeStackError),
    /// Underlying `UserdRing` / GPFIFO error.
    Ring(RingError),
    /// Underlying `sex_satin` pushbuffer encoding error.
    Push(&'static str),
}

impl From<RuntimeStackError> for CuError {
    fn from(err: RuntimeStackError) -> Self {
        match err {
            RuntimeStackError::Vram(VramError::OutOfMemory {
                requested,
                free_bytes,
                ..
            }) => Self::OutOfMemory {
                requested,
                free_bytes,
            },
            RuntimeStackError::Vram(VramError::NotFound { addr }) => Self::InvalidPointer(addr),
            RuntimeStackError::Ring(r) => Self::Ring(r),
            other => Self::Runtime(other),
        }
    }
}

impl From<RingError> for CuError {
    fn from(err: RingError) -> Self {
        Self::Ring(err)
    }
}

/// Result alias for SexOS CUDA operations.
pub type CuResult<T> = Result<T, CuError>;

/// Memory utilization snapshot returned by [`CudaDriver::cu_mem_get_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo {
    /// Total currently free GDDR6 bytes across the device heap.
    pub free_bytes: u64,
    /// Total managed GDDR6 bytes in the device heap.
    pub total_bytes: u64,
    /// Bytes currently allocated by the queried context.
    pub context_allocated_bytes: u64,
    /// Largest single contiguous free GDDR6 extent.
    pub largest_free_block: u64,
}

/// Summary returned by [`CudaDriver::cu_ctx_destroy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtxDestroySummary {
    /// Context that was destroyed.
    pub ctx: CuContextHandle,
    /// Number of streams torn down with the context.
    pub destroyed_streams: usize,
    /// Underlying `GpuRuntimeStack::close_client` reclamation and power summary.
    pub close: CloseSummary,
}

/// Validated `AMPERE_DMA_COPY_B` (`0xC7B5`) async DMA copy descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncCopyDescriptor {
    /// Transfer direction (H2D, D2H, or D2D).
    pub kind: CopyKind,
    /// Source virtual/bus address.
    pub src_va: u64,
    /// Destination virtual/bus address.
    pub dst_va: u64,
    /// Transfer size in bytes.
    pub bytes: u32,
    /// Completion semaphore GPU VA.
    pub fence_va: u64,
    /// Completion semaphore payload written when the Copy Engine finishes.
    pub fence_value: u32,
    /// Encoded `AMPERE_DMA_COPY_B` (`0xC7B5`) linear copy pushbuffer words.
    pub push_words: [u32; 13],
}

/// Receipt returned by [`CudaDriver::cu_memcpy_htod_async`],
/// [`CudaDriver::cu_memcpy_dtoh_async`], and [`CudaDriver::cu_memcpy_dtod_async`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopySubmission {
    pub stream: CuStreamHandle,
    pub descriptor: AsyncCopyDescriptor,
    pub gp_entry: GpEntry,
    pub commit: DoorbellCommit,
}

/// Kernel launch configuration passed to [`CudaDriver::cu_launch_kernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelLaunchConfig {
    /// 256-byte-aligned GPU virtual address of the compiled Queue Meta Data (QMD).
    pub qmd_gpu_va: u64,
    /// Grid dimensions in blocks (`gridDim`).
    pub grid_dim: Dim3,
    /// Block dimensions in threads (`blockDim`).
    pub block_dim: Dim3,
    /// Dynamic shared memory in bytes (default limit 48 KiB on SM 86).
    pub shared_mem_bytes: u32,
    /// Allow opt-in SM 86 extended shared memory up to 100 KiB.
    pub optin_shared_mem: bool,
    /// Emit a `C7C0` one-word completion semaphore release after `SEND_SIGNALING_PCAS2_B`.
    pub emit_fence: bool,
}

impl KernelLaunchConfig {
    /// Construct a standard SM 86 kernel launch configuration.
    pub const fn new(
        qmd_gpu_va: u64,
        grid_dim: Dim3,
        block_dim: Dim3,
        shared_mem_bytes: u32,
    ) -> Self {
        Self {
            qmd_gpu_va,
            grid_dim,
            block_dim,
            shared_mem_bytes,
            optin_shared_mem: false,
            emit_fence: true,
        }
    }
}

/// Receipt returned by [`CudaDriver::cu_launch_kernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchSubmission {
    pub stream: CuStreamHandle,
    pub qmd_gpu_va: u64,
    pub fence_value: u32,
    pub gp_entry: GpEntry,
    pub commit: DoorbellCommit,
    /// Number of 32-bit method words written to the stream pushbuffer.
    pub push_dwords: u32,
}

/// Synchronization snapshot returned by [`CudaDriver::cu_stream_synchronize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamSyncReport {
    pub stream: CuStreamHandle,
    /// True when hardware `USERD.GP_GET == USERD.GP_PUT` (all submitted work drained).
    pub synchronized: bool,
    /// Remaining GPFIFO entries still in flight (`0` when synchronized).
    pub in_flight: u32,
    /// Observed hardware `USERD.GP_GET`.
    pub gp_get: u32,
    /// Current producer `USERD.GP_PUT`.
    pub gp_put: u32,
    /// Last fence value submitted on this stream.
    pub last_submitted_fence: u32,
    /// Number of kernel syscalls issued by this stream (always `0`).
    pub syscalls_issued: u64,
}

/// Telemetry snapshot for a CUDA stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamStats {
    pub handle: CuStreamHandle,
    pub ctx: CuContextHandle,
    pub channel_id: u16,
    pub doorbell_token: u32,
    pub ring_entries: u32,
    pub in_flight: u32,
    pub available_slots: u32,
    pub submitted_dispatches: u64,
    pub submitted_copies: u64,
    pub doorbell_rings: u64,
    pub syscalls_issued: u64,
}

/// Deterministic in-memory [`DoorbellTransport`] for host tests and simulation.
///
/// Tracks `GP_PUT`, `GP_GET`, and every `VOLTA_USERMODE_A` doorbell token
/// without touching hardware MMIO or issuing syscalls.
#[derive(Clone, Debug)]
pub struct SimulatedDoorbell {
    hw_gp_get: u32,
    last_gp_put: u32,
    doorbell_rings: u64,
    last_token: Option<u32>,
    auto_drain: bool,
}

impl SimulatedDoorbell {
    /// Create a simulated doorbell transport.
    ///
    /// If `auto_drain` is `true`, each doorbell ring immediately advances
    /// `hw_gp_get = last_gp_put` (modeling an infinitely fast GPU). If `false`,
    /// the caller advances `hw_gp_get` explicitly via [`Self::advance_gp_get`]
    /// or [`Self::drain_all`] to test overlap and ring backpressure.
    pub const fn new(auto_drain: bool) -> Self {
        Self {
            hw_gp_get: 0,
            last_gp_put: 0,
            doorbell_rings: 0,
            last_token: None,
            auto_drain,
        }
    }

    /// Manually advance hardware `USERD.GP_GET` to `gp_get`.
    pub fn advance_gp_get(&mut self, gp_get: u32) {
        self.hw_gp_get = gp_get;
    }

    /// Drain all currently published entries (`hw_gp_get = last_gp_put`).
    pub fn drain_all(&mut self) {
        self.hw_gp_get = self.last_gp_put;
    }

    /// Total number of `VOLTA_USERMODE_A` doorbell rings observed.
    pub const fn doorbell_rings(&self) -> u64 {
        self.doorbell_rings
    }

    /// Last published `USERD.GP_PUT` index.
    pub const fn last_gp_put(&self) -> u32 {
        self.last_gp_put
    }

    /// Last channel work-submit token written to the doorbell.
    pub const fn last_token(&self) -> Option<u32> {
        self.last_token
    }
}

impl DoorbellTransport for SimulatedDoorbell {
    fn read_gp_get(&self) -> u32 {
        self.hw_gp_get
    }

    fn write_gp_put(&mut self, put: u32) {
        self.last_gp_put = put;
    }

    fn ring_doorbell(&mut self, token: u32) {
        self.doorbell_rings += 1;
        self.last_token = Some(token);
        if self.auto_drain {
            self.hw_gp_get = self.last_gp_put;
        }
    }
}

struct ContextRecord {
    dev: CuDevice,
    owner_pd: u32,
    tsg_id: u16,
    base_channel_id: u16,
    power_transition_on_create: PowerTransition,
    /// Active VRAM allocations owned by this context: `start_addr -> size`.
    allocations: BTreeMap<u64, u64>,
    streams: Vec<CuStreamHandle>,
}

struct StreamRecord {
    handle: CuStreamHandle,
    ctx: CuContextHandle,
    owner_pd: u32,
    flags: CuStreamFlags,
    ring: UserdRing,
    gpfifo: Vec<GpEntry>,
    pushbuf_gpu_va_base: u64,
    pushbuf_words: Vec<u32>,
    pushbuf_cursor: usize,
    fence_gpu_va: u64,
    next_fence_value: u32,
    compute_bound: bool,
    copy_bound: bool,
    submitted_dispatches: u64,
    submitted_copies: u64,
    doorbell_rings: u64,
    syscalls_issued: u64,
}

impl StreamRecord {
    fn alloc_pushbuf_slice(&mut self, dwords: usize) -> (u64, usize) {
        if self.pushbuf_cursor + dwords > self.pushbuf_words.len() {
            self.pushbuf_cursor = 0;
        }
        let start_idx = self.pushbuf_cursor;
        self.pushbuf_cursor += dwords;
        let gpu_va = self.pushbuf_gpu_va_base + (start_idx as u64) * 4;
        (gpu_va, start_idx)
    }

    fn next_fence(&mut self) -> u32 {
        let val = self.next_fence_value;
        self.next_fence_value = self.next_fence_value.wrapping_add(1).max(1);
        val
    }
}

/// Native SexOS CUDA Driver backed by [`GpuRuntimeStack`].
pub struct CudaDriver {
    initialized: bool,
    stack: GpuRuntimeStack,
    contexts: BTreeMap<CuContextHandle, ContextRecord>,
    streams: BTreeMap<CuStreamHandle, StreamRecord>,
    next_ctx_id: u32,
    next_stream_id: u32,
    next_stream_channel_id: u16,
}

impl CudaDriver {
    /// Create an uninitialized CUDA driver wrapping an Ampere GA104 [`GpuRuntimeStack`].
    ///
    /// Call [`Self::cu_init`] before creating contexts or querying devices.
    pub fn new(stack: GpuRuntimeStack) -> Self {
        Self {
            initialized: false,
            stack,
            contexts: BTreeMap::new(),
            streams: BTreeMap::new(),
            next_ctx_id: 1,
            next_stream_id: 1,
            next_stream_channel_id: 256,
        }
    }

    /// Read-only access to the underlying [`GpuRuntimeStack`].
    pub fn stack(&self) -> &GpuRuntimeStack {
        &self.stack
    }

    /// Mutable access to the underlying [`GpuRuntimeStack`] (e.g., for `tick_power`).
    pub fn stack_mut(&mut self) -> &mut GpuRuntimeStack {
        &mut self.stack
    }

    /// Current discrete GPU PCIe power state (`D0` or `D3Cold`).
    pub const fn power_state(&self) -> PowerState {
        self.stack.power_state()
    }

    /// Initialize the SexOS CUDA driver runtime (`cuInit(0)`).
    pub fn cu_init(&mut self, flags: u32) -> CuResult<()> {
        if flags != 0 {
            return Err(CuError::InvalidValue("cu_init flags must be 0"));
        }
        self.initialized = true;
        Ok(())
    }

    /// Resolve a CUDA device handle by ordinal (`cuDeviceGet`).
    ///
    /// Device `0` is the RTX 3070 Laptop GPU (GA104, SM 86).
    pub fn cu_device_get(&self, ordinal: u32) -> CuResult<CuDevice> {
        self.require_init()?;
        if ordinal != 0 {
            return Err(CuError::InvalidDevice(ordinal));
        }
        Ok(CuDevice(0))
    }

    /// Query a hardware attribute of the GA104 RTX 3070 Laptop GPU (`cuDeviceGetAttribute`).
    pub fn cu_device_get_attribute(
        &self,
        attrib: CuDeviceAttribute,
        dev: CuDevice,
    ) -> CuResult<u64> {
        self.require_init()?;
        if dev.0 != 0 {
            return Err(CuError::InvalidDevice(dev.0));
        }
        let value = match attrib {
            CuDeviceAttribute::ComputeCapabilityMajor => GA104_COMPUTE_CAP_MAJOR,
            CuDeviceAttribute::ComputeCapabilityMinor => GA104_COMPUTE_CAP_MINOR,
            CuDeviceAttribute::MultiprocessorCount => GA104_SM_COUNT,
            CuDeviceAttribute::TpcCount => GA104_TPC_COUNT,
            CuDeviceAttribute::TotalMemoryBytes => GA104_VRAM_BYTES,
            CuDeviceAttribute::WarpSize => GA104_WARP_SIZE,
            CuDeviceAttribute::MaxThreadsPerBlock => GA104_MAX_THREADS_PER_BLOCK,
            CuDeviceAttribute::MaxBlockDimX => GA104_MAX_BLOCK_DIM_X as u64,
            CuDeviceAttribute::MaxBlockDimY => GA104_MAX_BLOCK_DIM_Y as u64,
            CuDeviceAttribute::MaxBlockDimZ => GA104_MAX_BLOCK_DIM_Z as u64,
            CuDeviceAttribute::MaxGridDimX => GA104_MAX_GRID_DIM_X as u64,
            CuDeviceAttribute::MaxGridDimY => GA104_MAX_GRID_DIM_Y as u64,
            CuDeviceAttribute::MaxGridDimZ => GA104_MAX_GRID_DIM_Z as u64,
            CuDeviceAttribute::MaxSharedMemoryPerBlock => GA104_MAX_SHARED_MEM_PER_BLOCK,
            CuDeviceAttribute::MaxSharedMemoryPerBlockOptin => {
                GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN
            }
            // GA104 exposes dual async Copy Engines (H2D + D2H/D2D overlapping with compute).
            CuDeviceAttribute::AsyncEngineCount => 2,
            CuDeviceAttribute::ConcurrentKernels => 1,
            CuDeviceAttribute::CanMapHostMemory => 1,
            CuDeviceAttribute::UnifiedAddressing => 1,
        };
        Ok(value)
    }

    /// Create a CUDA context for Protection Domain `owner_pd` (`cuCtxCreate`).
    ///
    /// Acquires an isolated [`PreemptClass::Compute`] client TSG from
    /// [`GpuRuntimeStack`] and automatically wakes the RTX 3070 from `D3Cold`
    /// to `D0`.
    pub fn cu_ctx_create(
        &mut self,
        dev: CuDevice,
        owner_pd: u32,
        now_ms: u64,
    ) -> CuResult<CuContextHandle> {
        self.require_init()?;
        if dev.0 != 0 {
            return Err(CuError::InvalidDevice(dev.0));
        }
        if owner_pd == 0 {
            return Err(CuError::InvalidValue("owner_pd must be non-zero"));
        }

        let opened = self
            .stack
            .open_client(owner_pd, PreemptClass::Compute, now_ms)?;
        let handle = CuContextHandle(self.next_ctx_id);
        self.next_ctx_id += 1;

        self.contexts.insert(
            handle,
            ContextRecord {
                dev,
                owner_pd,
                tsg_id: opened.tsg.tsg_id,
                base_channel_id: opened.userd_ring.channel_id(),
                power_transition_on_create: opened.power_transition,
                allocations: BTreeMap::new(),
                streams: Vec::new(),
            },
        );
        Ok(handle)
    }

    /// Inspect the power transition emitted when `ctx` was created (e.g. `WakeToD0`).
    pub fn ctx_power_transition(&self, ctx: CuContextHandle) -> CuResult<PowerTransition> {
        let rec = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?;
        Ok(rec.power_transition_on_create)
    }

    /// Inspect `(dev, owner_pd, tsg_id, base_channel_id)` for an active context.
    pub fn ctx_info(&self, ctx: CuContextHandle) -> CuResult<(CuDevice, u32, u16, u16)> {
        let rec = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?;
        Ok((rec.dev, rec.owner_pd, rec.tsg_id, rec.base_channel_id))
    }

    /// Destroy a CUDA context (`cuCtxDestroy`).
    ///
    /// Tears down every stream belonging to `ctx`, reclaims 100% of GDDR6 VRAM
    /// allocated by `ctx` (leak-free), releases its hardware TSG, and notifies
    /// the hybrid power governor so the dGPU can return to `D3Cold` once idle.
    pub fn cu_ctx_destroy(
        &mut self,
        ctx: CuContextHandle,
        now_ms: u64,
    ) -> CuResult<CtxDestroySummary> {
        self.require_init()?;
        let rec = self
            .contexts
            .remove(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?;

        let destroyed_streams = rec.streams.len();
        for stream_handle in rec.streams {
            self.streams.remove(&stream_handle);
        }

        let close = self.stack.close_client(rec.owner_pd, now_ms);
        Ok(CtxDestroySummary {
            ctx,
            destroyed_streams,
            close,
        })
    }

    /// Allocate `bytes` of physical GDDR6 VRAM for `ctx` (`cuMemAlloc`).
    ///
    /// Automatically applies 2 MiB (`PAGE_2M`) alignment for allocations
    /// `>= 2 MiB` and 64 KiB (`PAGE_64K`) alignment for smaller allocations to
    /// maximize Ampere GMMU large/huge-page TLB coverage.
    pub fn cu_mem_alloc(&mut self, ctx: CuContextHandle, bytes: u64) -> CuResult<CuDevicePtr> {
        let align = if bytes >= PAGE_2M { PAGE_2M } else { PAGE_64K };
        self.cu_mem_alloc_aligned(ctx, bytes, align)
    }

    /// Allocate `bytes` of physical GDDR6 VRAM for `ctx` with explicit power-of-two `align`.
    pub fn cu_mem_alloc_aligned(
        &mut self,
        ctx: CuContextHandle,
        bytes: u64,
        align: u64,
    ) -> CuResult<CuDevicePtr> {
        self.require_init()?;
        if bytes == 0 {
            return Err(CuError::InvalidValue("cu_mem_alloc size must be non-zero"));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(CuError::InvalidValue("alignment must be a power of two"));
        }
        let owner_pd = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?
            .owner_pd;

        let alloc = self.stack.alloc_vram(owner_pd, bytes, align)?;
        if let Some(rec) = self.contexts.get_mut(&ctx) {
            rec.allocations.insert(alloc.addr, alloc.size);
        }
        Ok(CuDevicePtr(alloc.addr))
    }

    /// Free a GDDR6 VRAM allocation owned by `ctx` (`cuMemFree`).
    pub fn cu_mem_free(&mut self, ctx: CuContextHandle, ptr: CuDevicePtr) -> CuResult<u64> {
        self.require_init()?;
        let owner_pd = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?
            .owner_pd;

        let freed = self.stack.free_vram(owner_pd, ptr.0)?;
        if let Some(rec) = self.contexts.get_mut(&ctx) {
            rec.allocations.remove(&ptr.0);
        }
        Ok(freed.size)
    }

    /// Query free and total GDDR6 VRAM (`cuMemGetInfo`).
    pub fn cu_mem_get_info(&self, ctx: CuContextHandle) -> CuResult<MemInfo> {
        self.require_init()?;
        let rec = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?;
        let stats = self.stack.vram_stats();
        Ok(MemInfo {
            free_bytes: stats.free_bytes,
            total_bytes: stats.total_bytes,
            context_allocated_bytes: self.stack.vram().owner_allocated_bytes(rec.owner_pd),
            largest_free_block: stats.largest_free_block,
        })
    }

    /// Create a CUDA stream with its own zero-syscall [`UserdRing`] doorbell
    /// (`cuStreamCreate`).
    pub fn cu_stream_create(
        &mut self,
        ctx: CuContextHandle,
        flags: CuStreamFlags,
    ) -> CuResult<CuStreamHandle> {
        self.cu_stream_create_with_capacity(ctx, flags, DEFAULT_CLIENT_GPFIFO_ENTRIES)
    }

    /// Create a CUDA stream with an explicit power-of-two GPFIFO ring capacity.
    pub fn cu_stream_create_with_capacity(
        &mut self,
        ctx: CuContextHandle,
        flags: CuStreamFlags,
        ring_entries: u32,
    ) -> CuResult<CuStreamHandle> {
        self.require_init()?;
        let owner_pd = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?
            .owner_pd;

        let handle = CuStreamHandle(self.next_stream_id);
        self.next_stream_id += 1;

        let channel_id = self.next_stream_channel_id;
        self.next_stream_channel_id = self.next_stream_channel_id.wrapping_add(1);
        if self.next_stream_channel_id == 0 {
            self.next_stream_channel_id = 256;
        }
        let doorbell_token = doorbell_token_for_channel(channel_id);
        let ring = UserdRing::new(ring_entries, doorbell_token, owner_pd, channel_id)?;

        let va_window = STREAM_PUSHBUF_VA_BASE + (handle.0 as u64) * STREAM_VA_STRIDE;
        let stream = StreamRecord {
            handle,
            ctx,
            owner_pd,
            flags,
            ring,
            gpfifo: vec![GpEntry::default(); ring_entries as usize],
            pushbuf_gpu_va_base: va_window,
            pushbuf_words: vec![0u32; STREAM_PUSHBUF_DWORDS],
            pushbuf_cursor: 0,
            fence_gpu_va: va_window + STREAM_FENCE_VA_OFFSET,
            next_fence_value: 1,
            compute_bound: false,
            copy_bound: false,
            submitted_dispatches: 0,
            submitted_copies: 0,
            doorbell_rings: 0,
            syscalls_issued: 0,
        };

        self.streams.insert(handle, stream);
        if let Some(ctx_rec) = self.contexts.get_mut(&ctx) {
            ctx_rec.streams.push(handle);
        }
        Ok(handle)
    }

    /// Destroy a CUDA stream and tear down its zero-syscall [`UserdRing`] (`cuStreamDestroy`).
    pub fn cu_stream_destroy(&mut self, stream: CuStreamHandle) -> CuResult<()> {
        self.require_init()?;
        let rec = self
            .streams
            .remove(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        if let Some(ctx_rec) = self.contexts.get_mut(&rec.ctx) {
            ctx_rec.streams.retain(|&s| s != stream);
        }
        Ok(())
    }

    /// Synchronize a CUDA stream by refreshing `USERD.GP_GET` from `transport`
    /// with zero syscalls (`cuStreamSynchronize`).
    pub fn cu_stream_synchronize(
        &mut self,
        stream: CuStreamHandle,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<StreamSyncReport> {
        self.require_init()?;
        let rec = self
            .streams
            .get_mut(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        rec.ring.sync_get(transport)?;
        Ok(StreamSyncReport {
            stream,
            synchronized: rec.ring.is_empty(),
            in_flight: rec.ring.in_flight(),
            gp_get: rec.ring.cached_get(),
            gp_put: rec.ring.put(),
            last_submitted_fence: rec.next_fence_value.saturating_sub(1),
            syscalls_issued: rec.syscalls_issued,
        })
    }

    /// Query telemetry and `UserdRing` state for a CUDA stream.
    pub fn stream_stats(&self, stream: CuStreamHandle) -> CuResult<StreamStats> {
        self.require_init()?;
        let rec = self
            .streams
            .get(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        Ok(StreamStats {
            handle: rec.handle,
            ctx: rec.ctx,
            channel_id: rec.ring.channel_id(),
            doorbell_token: rec.ring.doorbell_token(),
            ring_entries: rec.ring.entries(),
            in_flight: rec.ring.in_flight(),
            available_slots: rec.ring.available_slots(),
            submitted_dispatches: rec.submitted_dispatches,
            submitted_copies: rec.submitted_copies,
            doorbell_rings: rec.doorbell_rings,
            syscalls_issued: rec.syscalls_issued,
        })
    }

    /// Inspect the stream's creation flags.
    pub fn stream_flags(&self, stream: CuStreamHandle) -> CuResult<CuStreamFlags> {
        let rec = self
            .streams
            .get(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        Ok(rec.flags)
    }

    /// Inspect the raw pushbuffer words recorded for a previously submitted [`GpEntry`]
    /// on `stream` (useful for hardware verification and tests).
    pub fn read_stream_pushbuf(&self, stream: CuStreamHandle, entry: GpEntry) -> CuResult<&[u32]> {
        let rec = self
            .streams
            .get(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        let va = entry.gpu_va();
        let len = entry.length_dwords() as usize;
        if va < rec.pushbuf_gpu_va_base {
            return Err(CuError::InvalidValue("GpEntry VA below stream pushbuf base"));
        }
        let offset_bytes = va - rec.pushbuf_gpu_va_base;
        let start_idx = (offset_bytes / 4) as usize;
        let end_idx = start_idx
            .checked_add(len)
            .ok_or(CuError::InvalidValue("pushbuf slice overflow"))?;
        rec.pushbuf_words
            .get(start_idx..end_idx)
            .ok_or(CuError::InvalidValue("GpEntry out of stream pushbuf range"))
    }

    /// Enqueue an asynchronous Host-to-Device copy (`cuMemcpyHtoDAsync`) on `stream`
    /// using `AMPERE_DMA_COPY_B` (`0xC7B5`), overlapping with concurrent compute streams.
    pub fn cu_memcpy_htod_async(
        &mut self,
        stream: CuStreamHandle,
        dst_device: CuDevicePtr,
        src_host_va: u64,
        bytes: u64,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<CopySubmission> {
        self.require_init()?;
        let ctx = self.stream_context(stream)?;
        self.validate_device_range(ctx, dst_device.0, bytes)?;
        if src_host_va == 0 {
            return Err(CuError::InvalidValue("src_host_va must be non-zero"));
        }
        self.enqueue_async_copy(
            stream,
            CopyKind::HostToDevice,
            src_host_va,
            dst_device.0,
            bytes,
            transport,
        )
    }

    /// Enqueue an asynchronous Device-to-Host copy (`cuMemcpyDtoHAsync`) on `stream`
    /// using `AMPERE_DMA_COPY_B` (`0xC7B5`), overlapping with concurrent compute streams.
    pub fn cu_memcpy_dtoh_async(
        &mut self,
        stream: CuStreamHandle,
        dst_host_va: u64,
        src_device: CuDevicePtr,
        bytes: u64,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<CopySubmission> {
        self.require_init()?;
        let ctx = self.stream_context(stream)?;
        self.validate_device_range(ctx, src_device.0, bytes)?;
        if dst_host_va == 0 {
            return Err(CuError::InvalidValue("dst_host_va must be non-zero"));
        }
        self.enqueue_async_copy(
            stream,
            CopyKind::DeviceToHost,
            src_device.0,
            dst_host_va,
            bytes,
            transport,
        )
    }

    /// Enqueue an asynchronous Device-to-Device copy (`cuMemcpyDtoDAsync`) on `stream`
    /// using `AMPERE_DMA_COPY_B` (`0xC7B5`), overlapping with concurrent compute streams.
    pub fn cu_memcpy_dtod_async(
        &mut self,
        stream: CuStreamHandle,
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        bytes: u64,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<CopySubmission> {
        self.require_init()?;
        let ctx = self.stream_context(stream)?;
        self.validate_device_range(ctx, src_device.0, bytes)?;
        self.validate_device_range(ctx, dst_device.0, bytes)?;
        self.enqueue_async_copy(
            stream,
            CopyKind::DeviceToDevice,
            src_device.0,
            dst_device.0,
            bytes,
            transport,
        )
    }

    /// Validate SM 86 launch parameters and submit an `AMPERE_COMPUTE_B` (`0xC7C0`)
    /// `SEND_PCAS_A` + `SEND_SIGNALING_PCAS2_B` dispatch onto `stream`'s zero-syscall
    /// [`UserdRing`] (`cuLaunchKernel`).
    pub fn cu_launch_kernel(
        &mut self,
        stream: CuStreamHandle,
        config: &KernelLaunchConfig,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<LaunchSubmission> {
        self.require_init()?;
        validate_kernel_launch(config)?;

        let rec = self
            .streams
            .get_mut(&stream)
            .ok_or(CuError::InvalidStream(stream))?;

        let (entry, fence_value, push_dwords) = encode_compute_dispatch(rec, config)?;
        let commit = rec.ring.submit_one(&mut rec.gpfifo, transport, entry)?;
        rec.submitted_dispatches += 1;
        rec.doorbell_rings += 1;

        Ok(LaunchSubmission {
            stream,
            qmd_gpu_va: config.qmd_gpu_va,
            fence_value,
            gp_entry: entry,
            commit,
            push_dwords,
        })
    }

    /// Batch-submit multiple validated `AMPERE_COMPUTE_B` (`0xC7C0`) kernel
    /// micro-dispatches onto `stream`'s zero-syscall [`UserdRing`] with a single
    /// `GP_PUT` publish and a single `VOLTA_USERMODE_A` doorbell ring.
    pub fn cu_launch_kernel_batch(
        &mut self,
        stream: CuStreamHandle,
        configs: &[KernelLaunchConfig],
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<(DoorbellCommit, Vec<GpEntry>)> {
        self.require_init()?;
        if configs.is_empty() {
            let rec = self
                .streams
                .get(&stream)
                .ok_or(CuError::InvalidStream(stream))?;
            return Ok((
                DoorbellCommit {
                    start_slot: rec.ring.put(),
                    count: 0,
                    new_put: rec.ring.put(),
                    doorbell_token: rec.ring.doorbell_token(),
                },
                Vec::new(),
            ));
        }

        for cfg in configs {
            validate_kernel_launch(cfg)?;
        }

        let rec = self
            .streams
            .get_mut(&stream)
            .ok_or(CuError::InvalidStream(stream))?;

        let mut entries = Vec::with_capacity(configs.len());
        for cfg in configs {
            let (entry, _, _) = encode_compute_dispatch(rec, cfg)?;
            entries.push(entry);
        }

        let commit = rec.ring.submit_batch(&mut rec.gpfifo, transport, &entries)?;
        rec.submitted_dispatches += configs.len() as u64;
        rec.doorbell_rings += 1;

        Ok((commit, entries))
    }

    fn require_init(&self) -> CuResult<()> {
        if !self.initialized {
            return Err(CuError::NotInitialized);
        }
        Ok(())
    }

    fn stream_context(&self, stream: CuStreamHandle) -> CuResult<CuContextHandle> {
        let rec = self
            .streams
            .get(&stream)
            .ok_or(CuError::InvalidStream(stream))?;
        Ok(rec.ctx)
    }

    fn validate_device_range(&self, ctx: CuContextHandle, addr: u64, bytes: u64) -> CuResult<()> {
        if bytes == 0 {
            return Err(CuError::InvalidValue("copy size must be non-zero"));
        }
        let end = addr
            .checked_add(bytes)
            .ok_or(CuError::InvalidValue("device address range overflow"))?;
        let rec = self
            .contexts
            .get(&ctx)
            .ok_or(CuError::InvalidContext(ctx))?;

        // Find the largest allocation starting at or below `addr` so both base
        // pointers and sub-allocated tensor slices inside 2 MiB slabs validate in O(log N).
        let Some((&alloc_start, &alloc_size)) = rec.allocations.range(..=addr).next_back() else {
            return Err(CuError::InvalidPointer(addr));
        };
        if end > alloc_start + alloc_size {
            return Err(CuError::InvalidPointer(addr));
        }
        Ok(())
    }

    fn enqueue_async_copy(
        &mut self,
        stream: CuStreamHandle,
        kind: CopyKind,
        src_va: u64,
        dst_va: u64,
        bytes: u64,
        transport: &mut impl DoorbellTransport,
    ) -> CuResult<CopySubmission> {
        if bytes == 0 || bytes > u32::MAX as u64 {
            return Err(CuError::InvalidValue(
                "async copy bytes must be in 1..=u32::MAX",
            ));
        }
        let bytes_u32 = bytes as u32;

        let rec = self
            .streams
            .get_mut(&stream)
            .ok_or(CuError::InvalidStream(stream))?;

        let fence_value = rec.next_fence();
        let fence_va = rec.fence_gpu_va;
        let copy_words = push::copy_linear(src_va, dst_va, bytes_u32, fence_va, fence_value)
            .ok_or(CuError::InvalidValue(
                "invalid or overlapping AMPERE_DMA_COPY_B transfer range",
            ))?;

        let bind_words = if rec.copy_bound { 0 } else { 2 };
        let total_dwords = bind_words + copy_words.len();
        let (push_va, start_idx) = rec.alloc_pushbuf_slice(total_dwords);

        let mut cursor = start_idx;
        if !rec.copy_bound {
            let mut p = Push::new(&mut rec.pushbuf_words[cursor..cursor + 2]);
            p.inc(SUBC_COPY, push::method::SET_OBJECT, &[AMPERE_DMA_COPY_B])
                .map_err(|_| CuError::Push("failed to encode C7B5 SET_OBJECT"))?;
            cursor += 2;
            rec.copy_bound = true;
        }
        rec.pushbuf_words[cursor..cursor + copy_words.len()].copy_from_slice(&copy_words);

        let gp_entry = GpEntry::encode(push_va, total_dwords as u32, false)?;
        let commit = rec.ring.submit_one(&mut rec.gpfifo, transport, gp_entry)?;
        rec.submitted_copies += 1;
        rec.doorbell_rings += 1;

        let _ = rec.owner_pd; // owner_pd validated through context lookup above
        Ok(CopySubmission {
            stream,
            descriptor: AsyncCopyDescriptor {
                kind,
                src_va,
                dst_va,
                bytes: bytes_u32,
                fence_va,
                fence_value,
                push_words: copy_words,
            },
            gp_entry,
            commit,
        })
    }
}

fn validate_kernel_launch(config: &KernelLaunchConfig) -> CuResult<()> {
    if config.grid_dim.x == 0
        || config.grid_dim.y == 0
        || config.grid_dim.z == 0
        || config.grid_dim.x > GA104_MAX_GRID_DIM_X
        || config.grid_dim.y > GA104_MAX_GRID_DIM_Y
        || config.grid_dim.z > GA104_MAX_GRID_DIM_Z
    {
        return Err(CuError::LaunchOutOfResources(
            "grid_dim exceeds SM 86 limits",
        ));
    }

    if config.block_dim.x == 0
        || config.block_dim.y == 0
        || config.block_dim.z == 0
        || config.block_dim.x > GA104_MAX_BLOCK_DIM_X
        || config.block_dim.y > GA104_MAX_BLOCK_DIM_Y
        || config.block_dim.z > GA104_MAX_BLOCK_DIM_Z
    {
        return Err(CuError::LaunchOutOfResources(
            "block_dim exceeds SM 86 limits",
        ));
    }

    let threads_per_block = config
        .block_dim
        .total()
        .ok_or(CuError::LaunchOutOfResources("block_dim thread overflow"))?;
    if threads_per_block > GA104_MAX_THREADS_PER_BLOCK {
        return Err(CuError::LaunchOutOfResources(
            "threads per block exceeds 1024 on SM 86",
        ));
    }

    let max_smem = if config.optin_shared_mem {
        GA104_MAX_SHARED_MEM_PER_BLOCK_OPTIN
    } else {
        GA104_MAX_SHARED_MEM_PER_BLOCK
    };
    if (config.shared_mem_bytes as u64) > max_smem {
        return Err(CuError::LaunchOutOfResources(
            "shared_mem_bytes exceeds SM 86 shared memory limit",
        ));
    }

    if config.qmd_gpu_va == 0 || config.qmd_gpu_va % 256 != 0 || config.qmd_gpu_va >= GPU_VA_40_LIMIT
    {
        return Err(CuError::InvalidValue(
            "qmd_gpu_va must be non-zero, 256-byte aligned, and < 2^40",
        ));
    }

    Ok(())
}

fn encode_compute_dispatch(
    rec: &mut StreamRecord,
    config: &KernelLaunchConfig,
) -> CuResult<(GpEntry, u32, u32)> {
    // Max words: 2 (optional SET_OBJECT) + 6 (dispatch: INVALIDATE + SEND_PCAS_A + SEND_SIGNALING_PCAS2_B) + 5 (optional semaphore release) = 13.
    let mut tmp = [0u32; 16];
    let mut p = Push::new(&mut tmp);

    if !rec.compute_bound {
        p.inc(SUBC_COMPUTE, push::method::SET_OBJECT, &[AMPERE_COMPUTE_B])
            .map_err(|_| CuError::Push("failed to encode C7C0 SET_OBJECT"))?;
        rec.compute_bound = true;
    }

    push::dispatch(&mut p, config.qmd_gpu_va)
        .map_err(|_| CuError::Push("failed to encode C7C0 SEND_PCAS_A/SEND_SIGNALING_PCAS2_B"))?;

    let fence_value = if config.emit_fence {
        let val = rec.next_fence();
        push::release_semaphore(&mut p, rec.fence_gpu_va, val)
            .map_err(|_| CuError::Push("failed to encode C7C0 release_semaphore"))?;
        val
    } else {
        0
    };

    let dwords = p.len();
    let (push_va, start_idx) = rec.alloc_pushbuf_slice(dwords);
    rec.pushbuf_words[start_idx..start_idx + dwords].copy_from_slice(p.words());

    let gp_entry = GpEntry::encode(push_va, dwords as u32, false)?;
    Ok((gp_entry, fence_value, dwords as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_gpu_nv::media_engines::{
        NV2080_ENGINE_TYPE_NVDEC0, NV2080_ENGINE_TYPE_NVENC0, NV2080_ENGINE_TYPE_OFA,
    };

    const GA104_ENGINES: &[u32] = &[
        1,
        9,
        NV2080_ENGINE_TYPE_NVDEC0,
        NV2080_ENGINE_TYPE_NVENC0,
        NV2080_ENGINE_TYPE_OFA,
    ];

    fn make_driver() -> CudaDriver {
        let stack = GpuRuntimeStack::for_ga104_d3cold(
            64 << 20,
            RTX_3070_VRAM_BYTES - (256 << 20),
            GA104_ENGINES,
            0,
        )
        .unwrap();
        let mut drv = CudaDriver::new(stack);
        drv.cu_init(0).unwrap();
        drv
    }

    #[test]
    fn device_attributes_match_rtx_3070_ga104_sm86() {
        let drv = make_driver();
        let dev = drv.cu_device_get(0).unwrap();
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::ComputeCapabilityMajor, dev),
            Ok(8)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::ComputeCapabilityMinor, dev),
            Ok(6)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::MultiprocessorCount, dev),
            Ok(46)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::TpcCount, dev),
            Ok(20)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::TotalMemoryBytes, dev),
            Ok(8 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::WarpSize, dev),
            Ok(32)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::MaxThreadsPerBlock, dev),
            Ok(1024)
        );
        assert_eq!(
            drv.cu_device_get_attribute(CuDeviceAttribute::MaxSharedMemoryPerBlock, dev),
            Ok(48 * 1024)
        );
    }

    #[test]
    fn launch_validation_rejects_invalid_sm86_parameters() {
        let mut drv = make_driver();
        let dev = drv.cu_device_get(0).unwrap();
        let ctx = drv.cu_ctx_create(dev, 42, 1_000).unwrap();
        let stream = drv.cu_stream_create(ctx, CuStreamFlags::Default).unwrap();
        let mut db = SimulatedDoorbell::new(true);

        // > 1024 threads per block
        let bad_threads = KernelLaunchConfig::new(0x10_0000, Dim3::linear(4), Dim3::new(32, 33, 1), 0);
        assert!(matches!(
            drv.cu_launch_kernel(stream, &bad_threads, &mut db),
            Err(CuError::LaunchOutOfResources(_))
        ));

        // > 48 KiB shared memory without opt-in
        let bad_smem = KernelLaunchConfig::new(0x10_0000, Dim3::linear(4), Dim3::linear(256), 49 * 1024);
        assert!(matches!(
            drv.cu_launch_kernel(stream, &bad_smem, &mut db),
            Err(CuError::LaunchOutOfResources(_))
        ));

        // Unaligned QMD VA
        let bad_qmd = KernelLaunchConfig::new(0x10_0080, Dim3::linear(4), Dim3::linear(256), 0);
        assert!(matches!(
            drv.cu_launch_kernel(stream, &bad_qmd, &mut db),
            Err(CuError::InvalidValue(_))
        ));

        // Valid launch succeeds with exact C7C0 SEND_PCAS_A / SEND_SIGNALING_PCAS2_B words
        let good = KernelLaunchConfig::new(0x10_0000, Dim3::linear(46), Dim3::linear(256), 48 * 1024);
        let sub = drv.cu_launch_kernel(stream, &good, &mut db).unwrap();
        let words = drv.read_stream_pushbuf(stream, sub.gp_entry).unwrap();
        // First dispatch binds AMPERE_COMPUTE_B (0xC7C0), invalidates caches, sends PCAS_A + PCAS2_B, releases semaphore.
        assert!(words.contains(&AMPERE_COMPUTE_B));
        assert!(words.contains(&((0x10_0000u64 >> 8) as u32)));
        assert_eq!(db.doorbell_rings(), 1);
    }
}
