// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Native SexOS SOMA Quantized & LoRA GPU Compute Kernels.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) crate targeting both:
//! - **AMD TUF A14 (`gfx1151` RDNA 3.5 Wave32, 32 GiB unified memory, 0 PCIe copies)**
//! - **Alienware x17 (`sm_86` RTX 3070 GA104 Warp32, 8 GiB discrete GDDR6)**
//!
//! Provides:
//! - Quantized block layouts & reference oracles: [`quant::BlockQ4K`],
//!   [`quant::BlockQ6K`], FP16/BF16 GEMV/GEMM.
//! - Transformer & SOMA `.craft` oracles: [`ops::rms_norm`], [`ops::rope_inplace`],
//!   [`ops::LoraCraftAdapter`], [`ops::LoraGradAccum`], [`ops::fnords_recover_step`]
//!   with compile-time read-only enforcement for RO PKU base weights ([`ops::BaseWeights`]).
//! - Validated SPIR-V 1.5 compute shader emitters consumable by `sex-bobbin`:
//!   [`spirv::spv_q4k_gemv`], [`spirv::spv_q6k_gemv`], [`spirv::spv_lora_fwd`],
//!   [`spirv::spv_lora_bwd`], and [`spirv::spv_fnords_recover`].
//! - Unified-memory dispatch descriptors ([`target::DispatchDescriptor`]).

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod math;
pub mod moba_m_cache;
pub mod ops;
pub mod quant;
pub mod spirv;
pub mod target;
pub mod turbo_kv;

/// Common error type for SOMA kernel reference oracles and dispatch builders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    /// Tensor or buffer slice lengths do not match the requested dimensions.
    DimensionMismatch,
    /// Dimension does not satisfy required alignment (e.g. multiple of 256 for Q4_K/Q6_K, or even for RoPE).
    UnalignedDimension,
    /// Invalid hyperparameter (e.g. zero rank, negative learning rate, invalid dispatch geometry).
    InvalidParameter,
}

pub use moba_m_cache::{
    should_use_rolling, FetchOutcome, RollingFootprint, RollingMemorCache, XnorBlockRouter,
    DEFAULT_HOT_CHUNKS, DEFAULT_XNOR_ROUTER_SEED, MIN_RECOMMENDED_ROLLING_CTX, MOBA_CHUNK_TOKENS,
};
pub use ops::{
    fnords_recover_step, rms_norm, rms_norm_batch, rope_inplace, rope_inv_freqs, BaseWeights,
    LoraCraftAdapter, LoraGradAccum, RopeMode,
};
pub use quant::{
    f32_slice_to_bf16, f32_slice_to_f16, gemm_bf16, gemm_f16, gemv_bf16, gemv_f16, gemv_q4k,
    gemv_q6k, pack_q4k_gpu_words, pack_q6k_gpu_words, BlockQ4K, BlockQ6K, Q4K_BLOCK_BYTES,
    Q4K_BLOCK_WORDS, Q6K_BLOCK_BYTES, Q6K_GPU_WORDS, QK_K,
};
pub use spirv::{
    spv_fnords_recover, spv_lora_bwd, spv_lora_fwd, spv_q4k_gemv, spv_q6k_gemv,
    validate_spirv_1_5, SpvModuleInfo, SpvValidationError, SPIRV_MAGIC, SPIRV_VERSION_1_5,
};
pub use target::{
    dispatch_fnords_recover, dispatch_lora_bwd, dispatch_lora_fwd, dispatch_q4k_gemv,
    dispatch_q6k_gemv, BufferAccess, BufferBindingDesc, DispatchDescriptor, GpuArchProfile,
    GpuTarget, MemoryDomain, SomaKernelKind,
};
pub use turbo_kv::{
    fwht_inplace, fwht_normalized_inplace, is_valid_turbo_dim, PreparedQuery, TurboKvCodec,
    TurboKvMode, LLOYD_MAX_2BIT, LLOYD_MAX_3BIT, LLOYD_MAX_4BIT, TURBO_KV_HEADER_BYTES,
    TURBO_KV_MAX_DIM,
};
