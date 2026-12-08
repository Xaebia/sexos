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
pub mod libcuda_abi;
pub mod ptx_frontend;
pub mod tensor_cores;
pub mod tensor_pool;

pub use driver::{
    AsyncCopyDescriptor, CopyKind, CopySubmission, CuContextHandle, CuDevice, CuDeviceAttribute,
    CuDevicePtr, CuError, CuResult, CuStreamFlags, CuStreamHandle, CudaDriver, CtxDestroySummary,
    Dim3, KernelLaunchConfig, LaunchSubmission, MemInfo, SimulatedDoorbell, StreamStats,
    StreamSyncReport, AMPERE_COMPUTE_B, AMPERE_DMA_COPY_B, GA104_COMPUTE_CAP_MAJOR,
    GA104_COMPUTE_CAP_MINOR, GA104_MAX_SHARED_MEM_PER_BLOCK, GA104_MAX_THREADS_PER_BLOCK,
    GA104_SM_COUNT, GA104_TPC_COUNT, GA104_VRAM_BYTES, GA104_WARP_SIZE,
};
pub use libcuda_abi::{
    libcuda_function_spirv, libcuda_reset_runtime, libcuda_stream_stats, sex_cuCtxCreate_v2,
    sex_cuCtxDestroy_v2, sex_cuDeviceGet, sex_cuDeviceGetCount, sex_cuFunctionRegister, sex_cuInit,
    sex_cuLaunchKernel, sex_cuMemAlloc_v2, sex_cuMemFree_v2, sex_cuMemGetInfo_v2,
    sex_cuMemcpyDtoHAsync_v2, sex_cuMemcpyHtoDAsync_v2, sex_cuModuleLoadPtxFunction,
    sex_cuStreamCreate, sex_cuStreamDestroy_v2, sex_cuStreamSynchronize, CUcontext, CUdevice,
    CUdeviceptr, CUfunction, CUresult, CUstream, CU_STREAM_NON_BLOCKING,
};
pub use ptx_frontend::{
    compile_ptx_to_spirv, emit_spirv_from_module, parse_ptx, spirv_enum, spirv_op,
    validate_spirv_words, PtxError, PtxInstruction, PtxKernel, PtxModule, PtxParam, PtxType,
    SpirvValidationReport, SPIRV_GENERATOR_SEXOS, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
pub use tensor_cores::{
    vk_khr_cooperative_matrix_properties, CooperativeMatrixProperties, FlashAttentionPlan,
    FlashAttentionSharedMem, GemmPlan, GemmSharedMemLayout, TensorCoreOp, VkComponentTypeKhr,
    VkScopeKhr, GA104_COOPERATIVE_MATRIX_SHAPES, GA104_DEFAULT_BOOST_CLOCK_MHZ,
    GA104_TENSOR_CORES_PER_SM, GA104_TOTAL_TENSOR_CORES, TENSOR_SMEM_ALIGN_BYTES,
};
pub use tensor_pool::{
    DmaLendAccess, GpudirectLoadDescriptor, TensorAllocation, TensorDType, TensorHandle,
    TensorPoolStats, TensorRole, TensorSlabPool, DMA_LEND_MAX_WINDOW_BYTES, SLAB_SIZE_BYTES,
    TENSOR_CORE_ALIGN,
};
