// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Bobbin: SexOS's shader compiler for NVIDIA GPUs. It turns the SPIR-V compute shaders
//! a Vulkan program hands to Satin (the SexOS Vulkan driver, `crates/sex-satin`) into
//! Ampere (sm_86) machine code for the RTX 3070 Laptop.
//!
//! Host-testable `no_std` + `alloc`. The machine code is checked by NVIDIA's own
//! `nvdisasm` in CI (`scripts/satin_host_gate.sh`); Mesa NAK (MIT) is the design
//! reference. Plan: `docs/SATIN_VULKAN_COMPUTE_PLAN_2026_11_29.md`.
#![no_std]
extern crate alloc;

pub mod gfx1151;
pub mod lower;
pub mod rdna35;
pub mod samples;
pub mod scene;
pub mod sched;
pub mod sm86;
pub mod spirv;
pub mod tensor;

pub use gfx1151::RadeonKernel;
pub use lower::{compile, compile_stage, Kernel, ShaderStage};
pub use rdna35::{compile_gfx1151, compile_gfx1151_stage};

/// Satin's root constant buffer (bound as c[0x0]) as compiled shaders read it.
/// The driver fills it per dispatch; `sex-satin::root` writes the same layout.
pub mod abi {
    /// `gl_NumWorkGroups` x, y, z (compute) or `base_vertex`, `base_instance`, `draw_id` (graphics).
    pub const NUM_GROUPS: u16 = 0x000;
    pub const BASE_VERTEX: u16 = 0x000;
    pub const BASE_INSTANCE: u16 = 0x004;
    pub const DRAW_ID: u16 = 0x008;
    /// Push constants, up to [`PUSH_MAX`] bytes.
    pub const PUSH: u16 = 0x010;
    pub const PUSH_MAX: u32 = 128;
    /// Graphics viewport info (`[width_f32, height_f32, min_depth_f32, max_depth_f32]`).
    pub const VIEWPORT: u16 = 0x090;
    /// 64-bit GPU addresses of storage buffers, set 0, binding n at `BUFFERS + 8 * n`.
    pub const BUFFERS: u16 = 0x100;
    pub const MAX_BINDINGS: u32 = 32;
    /// 32-bit byte sizes of the same buffers (for robustness and `arrayLength`).
    pub const BUFFER_SIZES: u16 = 0x200;
    /// Image/sampler descriptors (up to 16 entries of 16 bytes each: 0x280..0x380).
    /// Layout: +0x00 u64 VA, +0x08 u32 (width | (height << 16)), +0x0c u32 (pitch | (fmt << 24)).
    pub const IMAGES: u16 = 0x280;
    pub const MAX_IMAGES: u32 = 16;
    /// 64-bit GPU addresses of descriptor set tables for sets 1..=MAX_SETS (0x380..0x3c0).
    /// Each entry in set table `s` at `binding * 16` is `{ addr: u64, size: u32, flags: u32 }`.
    pub const SETS: u16 = 0x380;
    pub const MAX_SETS: u32 = 8;
    pub const ROOT_SIZE: u32 = 0x400;
}
