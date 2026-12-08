// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Native SexOS Compute / AI / CUDA Runtime (`no_std` + `alloc`).
//!
//! Provides a low-overhead CUDA-compatible Driver/Runtime API ([`driver`]) and
//! a 2 MiB GDDR6 tensor slab allocator with GPUDirect Storage `dma_lend`
//! descriptors ([`tensor_pool`]) targeting NVIDIA Ampere GA104 (RTX 3070 Laptop
//! GPU, SM 86, 46 SMs / 20 TPCs, 8 GiB GDDR6).
//!
//! Unlike Linux `ioctl` or Windows WDDM kernel submission paths, every CUDA
//! stream owns a capability-isolated zero-syscall [`sex_gpu_nv::userd_ring::UserdRing`]
//! doorbell (`AMPERE_CHANNEL_GPFIFO_A` `0xC56F` + `VOLTA_USERMODE_A` `0xC361`),
//! enabling `<1–2 µs` kernel dispatches (`AMPERE_COMPUTE_B` `0xC7C0`) and
//! overlapping async DMA transfers (`AMPERE_DMA_COPY_B` `0xC7B5`).
#![no_std]

extern crate alloc;

pub mod driver;
pub mod tensor_pool;

pub use driver::{
    AsyncCopyDescriptor, CopyKind, CopySubmission, CuContextHandle, CuDevice, CuDeviceAttribute,
    CuDevicePtr, CuError, CuResult, CuStreamFlags, CuStreamHandle, CudaDriver, CtxDestroySummary,
    Dim3, KernelLaunchConfig, LaunchSubmission, MemInfo, SimulatedDoorbell, StreamStats,
    StreamSyncReport, AMPERE_COMPUTE_B, AMPERE_DMA_COPY_B, GA104_COMPUTE_CAP_MAJOR,
    GA104_COMPUTE_CAP_MINOR, GA104_MAX_SHARED_MEM_PER_BLOCK, GA104_MAX_THREADS_PER_BLOCK,
    GA104_SM_COUNT, GA104_TPC_COUNT, GA104_VRAM_BYTES, GA104_WARP_SIZE,
};
pub use tensor_pool::{
    DmaLendAccess, GpudirectLoadDescriptor, TensorAllocation, TensorDType, TensorHandle,
    TensorPoolStats, TensorRole, TensorSlabPool, DMA_LEND_MAX_WINDOW_BYTES, SLAB_SIZE_BYTES,
    TENSOR_CORE_ALIGN,
};
