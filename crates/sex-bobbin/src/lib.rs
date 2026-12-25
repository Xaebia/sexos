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
pub mod graphics;
pub mod imma;
mod inline;
pub mod lower;
mod rays;
pub mod rdna35;
pub mod samples;
pub mod sched;
pub mod sm86;
pub mod spirv;
pub mod tensor;

pub use gfx1151::RadeonKernel;
pub use lower::{compile, compile_graphics, compile_pair, compile_with, ImageKind, ImagePair, ImageSlot, Kernel, Options, Tuning};
pub use graphics::Stage;
pub use rdna35::compile_gfx1151;

/// Satin's root constant buffer (bound as c[0x0]) as compiled shaders read it.
/// The driver fills it per dispatch; `sex-satin::root` writes the same layout.
pub mod abi {
    /// `gl_NumWorkGroups` x, y, z.
    pub const NUM_GROUPS: u16 = 0x000;
    /// Push constants, up to [`PUSH_MAX`] bytes.
    pub const PUSH: u16 = 0x010;
    pub const PUSH_MAX: u32 = 128;
    /// 64-bit GPU addresses of storage buffers, set 0, binding n at `BUFFERS + 8 * n`.
    pub const BUFFERS: u16 = 0x100;
    pub const MAX_BINDINGS: u32 = 32;
    /// 32-bit byte sizes of the same buffers (for robustness and `arrayLength`).
    pub const BUFFER_SIZES: u16 = 0x200;
    pub const ROOT_SIZE: u32 = 0x280;
}
