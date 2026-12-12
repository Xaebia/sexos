// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS GPU Build-Accelerator (`sex-build-gpu`)**
//!
//! Offloads the massively data-parallel stages of building SexOS and large software trees
//! to NVIDIA Ampere GPUs (`sexgpu-nv` `0xC7C0` / `sex-cuda` / NVK SPIR-V 1.5 compute)
//! with bit-exact CPU reference executors and parity verification:
//!
//! 1. [`merkle_hash`] — Whole-tree batch content hashing (GPUDirect CE2 `0xC7B5` + `0xC7C0` compute)
//! 2. [`opcode_scan`] — Batch `WRPKRU` / `XRSTOR` / `XRSTORS` OS-image safety gate
//! 3. [`link_accel`]  — Parallel linker `SHF_MERGE | SHF_STRINGS`, `.gnu.hash` symbol table & ELF64 relocation batcher for `wild`
//! 4. [`pack_accel`]  — Block-parallel 64 KiB LZ4/Denim compression & `patchwork` A/B binary delta packer

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod link_accel;
pub mod merkle_hash;
pub mod opcode_scan;
pub mod pack_accel;
pub mod spirv;

use alloc::vec;
use alloc::vec::Vec;

use spirv::ComputeKernelArtifact;

/// Returns all 8 WGSL + validated SPIR-V 1.5 compute shader artifacts across the 4 engines.
pub fn all_compute_kernels() -> Vec<ComputeKernelArtifact> {
    vec![
        merkle_hash::merkle_chunk_hash_kernel(),
        merkle_hash::merkle_reduce_kernel(),
        opcode_scan::opcode_scan_kernel(),
        link_accel::string_merge_hash_kernel(),
        link_accel::symbol_hash_kernel(),
        link_accel::reloc_apply_kernel(),
        pack_accel::pack_compress_kernel(),
        pack_accel::delta_match_kernel(),
    ]
}
