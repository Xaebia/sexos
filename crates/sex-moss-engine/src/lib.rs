// SPDX-License-Identifier: GPL-3.0-only
//! Native `#![no_std]` + `alloc` GPU MOSS-TTS inference engine for SexOS.
//!
//! Targets two zero-syscall bare-metal GPU execution paths:
//! - **NVIDIA Ampere (`0xC7C0` `AMPERE_COMPUTE_B`)**: chains an entire 12.5 Hz
//!   (80 ms) acoustic frame through hardware `DEPENDENT_QMD0` descriptors with a
//!   single-doorbell pushbuffer and tail-only `RELEASE0` completion semaphore.
//! - **AMD RDNA 3.5 Strix Halo (`Radeon 8060S` / GC 11.5.1)**: emits a unified-
//!   memory PM4 compute indirect buffer writing directly to a shared LPDDR5X
//!   audio ring buffer with zero PCIe copies.
//!
//! Includes VRAM budgeting (`LocalV15 + HybridQ4kFp16` verified inside 8 GiB),
//! M1 NVMe→BAR1 P2P weight staging planning with `0xC7B5` DMA fallback, T1
//! GA104 Tensor Core unlock metadata, and optional 0 ms speculative Klatt
//! warm-up previews via `sex-voice`.
#![no_std]

extern crate alloc;

pub mod amd_graph;
pub mod model;
pub mod nv_graph;
pub mod pipeline;

pub use amd_graph::{
    AmdGraphError, AmdShaderEntry, BakedAmdFrameIb, StrixHaloFrameConfig, StrixHaloShaderTable,
    STRIX_HALO_GC1151_SEGMENTS,
};
pub use model::{ModelSpec, MossModelArch, QuantPolicy, RvqProfile, VramBudget};
pub use nv_graph::{
    AmpereFrameGraphConfig, AmpereShaderTable, BakedAmpereFrameGraph, NvGraphError,
    P2pWeightLoadPlan, SpeedSelectorState, TensorCoreUnlockSpec, VramRegion, CONTROL_VA_LIMIT,
    VRAM_ALIGN_2M,
};
pub use pipeline::{
    FrameDispatch, GpuBackendConfig, MossStreamSession, PipelineError, SessionState,
    SessionTelemetry, VoiceBankKvHandle,
};
