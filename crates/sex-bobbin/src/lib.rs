// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bobbin: SexOS's shader compiler for NVIDIA GPUs. It turns the SPIR-V compute shaders
//! a Vulkan program hands to Satin (the SexOS Vulkan driver, `crates/sex-satin`) into
//! Ampere (sm_86) machine code for the RTX 3070 Laptop.
//!
//! Host-testable `no_std` + `alloc`. Named sources:
//! - Mesa 25.0.3 NAK / NVK (`https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-25.0.3/src/nouveau`, MIT License)
//! - NVIDIA `open-gpu-doc` commit `9fdf5c4062007929d9f4e6cbad9c9771fe61b880` (`clc797.h`, `clc797sph.h`, `clc7c0qmd.h`, MIT License)
//! - Khronos SPIR-V Specification v1.6 (`spirv.rs`)
//! - LLVM AMDGPU backend (`llvm-mc --arch=amdgcn --mcpu=gfx1151`, Apache-2.0 WITH LLVM-exception)
//! - NVIDIA `nvidia-cuda-nvdisasm` CI oracle (`scripts/satin_host_gate.sh`, `scripts/satin_oracle.py`).
//! Plan: `docs/SATIN_VULKAN_COMPUTE_PLAN_2026_11_29.md`.
#![no_std]
extern crate alloc;

pub mod gfx1151;
pub mod lower;
pub mod rdna35;
pub mod samples;
pub mod scene;
pub mod sched;
pub mod sm86;
pub mod sph;
pub mod spirv;
pub mod tensor;

pub use gfx1151::RadeonKernel;
pub use lower::{compile, compile_stage, Kernel, ShaderStage};
pub use rdna35::{compile_gfx1151, compile_gfx1151_stage};
pub use sph::{Sph, SPH_BYTES, SPH_CORE_BYTES};

/// Satin's root constant buffer (bound as c[0x0]) as compiled shaders read it.
/// The driver fills it per dispatch; `sex-satin::root` writes the same layout.
/// Kept at `ROOT_SIZE = 0x280` for binary ABI stability with existing compute/QMD paths.
pub mod abi {
    /// `gl_NumWorkGroups` x, y, z (compute) or `base_vertex`, `base_instance`, `draw_id` (graphics).
    pub const NUM_GROUPS: u16 = 0x000;
    pub const BASE_VERTEX: u16 = 0x000;
    pub const BASE_INSTANCE: u16 = 0x004;
    pub const DRAW_ID: u16 = 0x008;
    /// Push constants, up to [`PUSH_MAX`] bytes.
    pub const PUSH: u16 = 0x010;
    pub const PUSH_MAX: u32 = 128;
    /// Graphics viewport info (`[width_f32, height_f32, min_depth_f32, max_depth_f32]`),
    /// stored inside the reserved `0x090..0x100` root region.
    pub const VIEWPORT: u16 = 0x090;
    /// Optional 64-bit GPU address of an [`ext`] extended descriptor table (`ExtRoot`)
    /// for multi-set descriptor tables (`set > 0`) and image/sampler descriptors.
    pub const EXT_PTR: u16 = 0x0a0;
    /// 64-bit GPU addresses of storage buffers, set 0, binding n at `BUFFERS + 8 * n`.
    pub const BUFFERS: u16 = 0x100;
    pub const MAX_BINDINGS: u32 = 32;
    /// 32-bit byte sizes of the same buffers (for robustness and `arrayLength`).
    pub const BUFFER_SIZES: u16 = 0x200;
    pub const ROOT_SIZE: u32 = 0x280;

    /// Secondary extended descriptor table (`ExtRoot`), addressed via `EXT_PTR` (and/or CB1).
    pub mod ext {
        /// Image/sampler descriptors (up to 16 entries of 16 bytes each: 0x000..0x100).
        /// Layout: +0x00 u64 VA, +0x08 u32 (width | (height << 16)), +0x0c u32 (pitch | (fmt << 24)).
        pub const IMAGES: u16 = 0x000;
        pub const MAX_IMAGES: u32 = 16;
        /// 64-bit GPU addresses of descriptor set tables for sets 1..=MAX_SETS (0x100..0x140).
        /// Each entry in set table `s` at `binding * 16` is `{ addr: u64, size: u32, flags: u32 }`.
        pub const SETS: u16 = 0x100;
        pub const MAX_SETS: u32 = 8;
        pub const EXT_SIZE: u32 = 0x180;
    }
}
