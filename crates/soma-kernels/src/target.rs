// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Target GPU architecture profiles and unified-memory dispatch descriptors for
//! SOMA compute kernels on SexOS:
//! - **AMD TUF A14 (`gfx1151`, RDNA 3.5 Wave32, 32 GiB unified LPDDR5X)** -> **0 PCIe copies**
//! - **Alienware x17 (`sm_86`, RTX 3070 GA104 Warp32, 8 GiB discrete GDDR6)**

use alloc::vec;
use alloc::vec::Vec;

use crate::quant::{Q4K_BLOCK_BYTES, Q6K_GPU_WORDS, QK_K};
use crate::KernelError;

/// Hardware GPU compute targets supported by `soma-kernels`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTarget {
    /// AMD Ryzen AI / Strix Halo / Radeon 890M on ASUS TUF A14 (`gfx1151`,
    /// RDNA 3.5 Wave32, 32 GiB unified coherent memory -> 0 PCIe copies).
    AmdTufA14Gfx1151,
    /// NVIDIA GeForce RTX 3070 Laptop on Alienware x17 (`sm_86`, Ampere GA104
    /// Warp32, 8 GiB discrete GDDR6 VRAM).
    AlienwareX17Sm86,
}

/// Static hardware capabilities and ABI parameters for a SOMA GPU target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArchProfile {
    pub target: GpuTarget,
    pub isa_name: &'static str,
    /// Native SIMD subgroup width (32 on both `gfx1151` Wave32 and `sm_86` Warp32).
    pub subgroup_size: u32,
    /// Whether CPU and GPU share coherent unified memory (0 PCIe copies).
    pub unified_memory: bool,
    /// Total addressable GPU memory pool in bytes.
    pub memory_pool_bytes: u64,
    /// Maximum workgroup dimensions `(x, y, z)`.
    pub max_workgroup_size: [u32; 3],
    /// Maximum shared / LDS memory per workgroup in bytes.
    pub shared_mem_bytes: u32,
    /// Enable RDNA 3.5 `CS_W32_EN` Wave32 dispatch mode (always true for Wave32/Warp32).
    pub wave32_en: bool,
    /// Enforces read-only PKU / GPU page-table mapping for base model weights `W_base`.
    pub pku_ro_base_weights: bool,
}

impl GpuTarget {
    /// Return the static architecture profile for this GPU target.
    pub const fn profile(self) -> GpuArchProfile {
        match self {
            GpuTarget::AmdTufA14Gfx1151 => GpuArchProfile {
                target: GpuTarget::AmdTufA14Gfx1151,
                isa_name: "gfx1151",
                subgroup_size: 32,
                unified_memory: true,
                memory_pool_bytes: 32u64 * 1024 * 1024 * 1024,
                max_workgroup_size: [1024, 1024, 1024],
                shared_mem_bytes: 65_536,
                wave32_en: true,
                pku_ro_base_weights: true,
            },
            GpuTarget::AlienwareX17Sm86 => GpuArchProfile {
                target: GpuTarget::AlienwareX17Sm86,
                isa_name: "sm_86",
                subgroup_size: 32,
                unified_memory: false,
                memory_pool_bytes: 8u64 * 1024 * 1024 * 1024,
                max_workgroup_size: [1024, 1024, 64],
                shared_mem_bytes: 49_152,
                wave32_en: true,
                pku_ro_base_weights: true,
            },
        }
    }
}

/// Memory placement domain for a shader buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryDomain {
    /// Coherent unified CPU+GPU memory (AMD TUF A14 `gfx1151`, 0 PCIe copies).
    UnifiedZeroCopy,
    /// Discrete device-local VRAM (Alienware x17 `sm_86` resident weights).
    DeviceLocalVram,
    /// Host-pinned staging buffer requiring PCIe DMA transfer on discrete GPUs.
    HostPinnedStaging,
}

/// Memory access contract for a shader buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferAccess {
    /// Strictly read-only PKU-protected base model weights (`W_base`).
    ReadOnlyPku,
    /// Read-only tensor / activation / anchor input.
    ReadOnly,
    /// Read-write accumulator or `.craft` adapter buffer.
    ReadWrite,
    /// Write-only output buffer.
    WriteOnly,
}

/// Descriptor for a single storage buffer binding in descriptor set 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferBindingDesc {
    pub set: u32,
    pub binding: u32,
    pub name: &'static str,
    pub size_bytes: u64,
    pub access: BufferAccess,
    pub domain: MemoryDomain,
    /// `false` for all unified-memory bindings on `gfx1151` and resident VRAM weights.
    pub requires_pcie_copy: bool,
}

/// Identifier of each SOMA SPIR-V 1.5 compute kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SomaKernelKind {
    Q4KGemv,
    Q6KGemv,
    LoraFwd,
    LoraBwd,
    FnordsRecover,
}

/// Complete target-aware GPU dispatch descriptor consumable by `sex-bobbin`
/// (`sm_86` QMD) and `sex-gpu-amd-accel` (`gfx1151` PM4 `Dispatch`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchDescriptor {
    pub kernel: SomaKernelKind,
    pub target: GpuTarget,
    pub workgroup_size: [u32; 3],
    pub workgroup_count: [u32; 3],
    pub push_constants: Vec<u32>,
    pub bindings: Vec<BufferBindingDesc>,
    pub shared_memory_bytes: u32,
    /// Wave32 (`CS_W32_EN`) on `gfx1151` / Warp32 on `sm_86`.
    pub wave32_mode: bool,
    /// Number of PCIe DMA copies required for this dispatch (`0` on TUF A14 `gfx1151`).
    pub pcie_copy_count: u32,
    /// Total PCIe transfer volume in bytes (`0` on TUF A14 `gfx1151`).
    pub pcie_copy_bytes: u64,
}

impl DispatchDescriptor {
    /// Verify invariants: zero PCIe copies on unified-memory targets, non-zero
    /// dispatch dimensions, Wave32/Warp32 multiple workgroup size, and no
    /// writable bindings marked as PKU base weights.
    pub fn validate(&self) -> Result<(), KernelError> {
        let profile = self.target.profile();
        let wg_threads = self.workgroup_size[0]
            .checked_mul(self.workgroup_size[1])
            .and_then(|v| v.checked_mul(self.workgroup_size[2]))
            .ok_or(KernelError::InvalidParameter)?;
        if wg_threads == 0 || wg_threads % profile.subgroup_size != 0 {
            return Err(KernelError::InvalidParameter);
        }
        if self.workgroup_count.iter().any(|&g| g == 0) {
            return Err(KernelError::InvalidParameter);
        }
        if self.shared_memory_bytes > profile.shared_mem_bytes {
            return Err(KernelError::InvalidParameter);
        }
        if profile.unified_memory && (self.pcie_copy_count != 0 || self.pcie_copy_bytes != 0) {
            return Err(KernelError::InvalidParameter);
        }
        for b in &self.bindings {
            if b.set != 0 || b.binding >= 32 {
                return Err(KernelError::InvalidParameter);
            }
            if profile.unified_memory
                && (b.domain != MemoryDomain::UnifiedZeroCopy || b.requires_pcie_copy)
            {
                return Err(KernelError::InvalidParameter);
            }
        }
        Ok(())
    }
}

fn binding_desc(
    target: GpuTarget,
    binding: u32,
    name: &'static str,
    size_bytes: u64,
    access: BufferAccess,
    resident_on_discrete: bool,
) -> BufferBindingDesc {
    if target.profile().unified_memory {
        BufferBindingDesc {
            set: 0,
            binding,
            name,
            size_bytes,
            access,
            domain: MemoryDomain::UnifiedZeroCopy,
            requires_pcie_copy: false,
        }
    } else if resident_on_discrete {
        BufferBindingDesc {
            set: 0,
            binding,
            name,
            size_bytes,
            access,
            domain: MemoryDomain::DeviceLocalVram,
            requires_pcie_copy: false,
        }
    } else {
        BufferBindingDesc {
            set: 0,
            binding,
            name,
            size_bytes,
            access,
            domain: MemoryDomain::HostPinnedStaging,
            requires_pcie_copy: true,
        }
    }
}

fn finalize_dispatch(
    kernel: SomaKernelKind,
    target: GpuTarget,
    workgroup_size: [u32; 3],
    workgroup_count: [u32; 3],
    push_constants: Vec<u32>,
    bindings: Vec<BufferBindingDesc>,
    shared_memory_bytes: u32,
) -> DispatchDescriptor {
    let mut pcie_copy_count = 0u32;
    let mut pcie_copy_bytes = 0u64;
    for b in &bindings {
        if b.requires_pcie_copy {
            pcie_copy_count += 1;
            pcie_copy_bytes = pcie_copy_bytes.saturating_add(b.size_bytes);
        }
    }
    DispatchDescriptor {
        kernel,
        target,
        workgroup_size,
        workgroup_count,
        push_constants,
        bindings,
        shared_memory_bytes,
        wave32_mode: target.profile().wave32_en,
        pcie_copy_count,
        pcie_copy_bytes,
    }
}

#[inline]
fn div_ceil_u32(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

/// Build a dispatch descriptor for `spv_q4k_gemv` (`local_size = (32, 4, 1)`).
pub fn dispatch_q4k_gemv(
    target: GpuTarget,
    rows: u32,
    cols: u32,
) -> Result<DispatchDescriptor, KernelError> {
    if rows == 0 || cols == 0 || (cols as usize) % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = (cols as u64) / (QK_K as u64);
    let w_bytes = (rows as u64) * blocks_per_row * (Q4K_BLOCK_BYTES as u64);
    let x_bytes = (cols as u64) * 4;
    let o_bytes = (rows as u64) * 4;

    let bindings = vec![
        binding_desc(target, 0, "w_q4k_ro_pku", w_bytes, BufferAccess::ReadOnlyPku, true),
        binding_desc(target, 1, "x_in", x_bytes, BufferAccess::ReadOnly, false),
        binding_desc(target, 2, "y_out", o_bytes, BufferAccess::WriteOnly, false),
    ];
    let desc = finalize_dispatch(
        SomaKernelKind::Q4KGemv,
        target,
        [32, 4, 1],
        [div_ceil_u32(rows, 4), 1, 1],
        vec![cols, rows],
        bindings,
        0,
    );
    desc.validate()?;
    Ok(desc)
}

/// Build a dispatch descriptor for `spv_q6k_gemv` (`local_size = (32, 4, 1)`).
pub fn dispatch_q6k_gemv(
    target: GpuTarget,
    rows: u32,
    cols: u32,
) -> Result<DispatchDescriptor, KernelError> {
    if rows == 0 || cols == 0 || (cols as usize) % QK_K != 0 {
        return Err(KernelError::UnalignedDimension);
    }
    let blocks_per_row = (cols as u64) / (QK_K as u64);
    let w_bytes = (rows as u64) * blocks_per_row * ((Q6K_GPU_WORDS * 4) as u64);
    let x_bytes = (cols as u64) * 4;
    let o_bytes = (rows as u64) * 4;

    let bindings = vec![
        binding_desc(target, 0, "w_q6k_ro_pku", w_bytes, BufferAccess::ReadOnlyPku, true),
        binding_desc(target, 1, "x_in", x_bytes, BufferAccess::ReadOnly, false),
        binding_desc(target, 2, "y_out", o_bytes, BufferAccess::WriteOnly, false),
    ];
    let desc = finalize_dispatch(
        SomaKernelKind::Q6KGemv,
        target,
        [32, 4, 1],
        [div_ceil_u32(rows, 4), 1, 1],
        vec![cols, rows],
        bindings,
        0,
    );
    desc.validate()?;
    Ok(desc)
}

/// Build a dispatch descriptor for `spv_lora_fwd` (`local_size = (32, 4, 1)`).
pub fn dispatch_lora_fwd(
    target: GpuTarget,
    out_dim: u32,
    in_dim: u32,
    rank: u32,
    alpha: f32,
) -> Result<DispatchDescriptor, KernelError> {
    if out_dim == 0 || in_dim == 0 || rank == 0 {
        return Err(KernelError::InvalidParameter);
    }
    let scale = alpha / (rank as f32);
    let bindings = vec![
        binding_desc(target, 0, "y_base_ro", (out_dim as u64) * 4, BufferAccess::ReadOnlyPku, true),
        binding_desc(target, 1, "lora_a", (rank as u64) * (in_dim as u64) * 4, BufferAccess::ReadOnly, true),
        binding_desc(target, 2, "lora_b", (out_dim as u64) * (rank as u64) * 4, BufferAccess::ReadOnly, true),
        binding_desc(target, 3, "x_in", (in_dim as u64) * 4, BufferAccess::ReadOnly, false),
        binding_desc(target, 4, "y_out", (out_dim as u64) * 4, BufferAccess::WriteOnly, false),
    ];
    let desc = finalize_dispatch(
        SomaKernelKind::LoraFwd,
        target,
        [32, 4, 1],
        [div_ceil_u32(out_dim, 4), 1, 1],
        vec![out_dim, in_dim, rank, scale.to_bits()],
        bindings,
        0,
    );
    desc.validate()?;
    Ok(desc)
}

/// Build a dispatch descriptor for `spv_lora_bwd` (`local_size = (64, 1, 1)`).
pub fn dispatch_lora_bwd(
    target: GpuTarget,
    out_dim: u32,
    in_dim: u32,
    rank: u32,
    alpha: f32,
) -> Result<DispatchDescriptor, KernelError> {
    if out_dim == 0 || in_dim == 0 || rank == 0 {
        return Err(KernelError::InvalidParameter);
    }
    let scale = alpha / (rank as f32);
    let n_a = (rank as u64) * (in_dim as u64);
    let n_b = (out_dim as u64) * (rank as u64);
    let max_elems = if n_a > n_b { n_a } else { n_b };
    let groups_x = u32::try_from(max_elems.div_ceil(64)).map_err(|_| KernelError::InvalidParameter)?;

    let bindings = vec![
        binding_desc(target, 0, "x_in", (in_dim as u64) * 4, BufferAccess::ReadOnly, false),
        binding_desc(target, 1, "grad_y", (out_dim as u64) * 4, BufferAccess::ReadOnly, false),
        binding_desc(target, 2, "h_hidden", (rank as u64) * 4, BufferAccess::ReadOnly, false),
        binding_desc(target, 3, "g_hidden", (rank as u64) * 4, BufferAccess::ReadOnly, false),
        binding_desc(target, 4, "grad_a", n_a * 4, BufferAccess::ReadWrite, true),
        binding_desc(target, 5, "grad_b", n_b * 4, BufferAccess::ReadWrite, true),
    ];
    let desc = finalize_dispatch(
        SomaKernelKind::LoraBwd,
        target,
        [64, 1, 1],
        [groups_x, 1, 1],
        vec![out_dim, in_dim, rank, scale.to_bits()],
        bindings,
        0,
    );
    desc.validate()?;
    Ok(desc)
}

/// Build a dispatch descriptor for `spv_fnords_recover` (`local_size = (64, 1, 1)`).
pub fn dispatch_fnords_recover(
    target: GpuTarget,
    len: u32,
    lr: f32,
    lambda: f32,
    clip_val: f32,
) -> Result<DispatchDescriptor, KernelError> {
    if len == 0 || lr < 0.0 || lambda < 0.0 || clip_val <= 0.0 {
        return Err(KernelError::InvalidParameter);
    }
    let bytes = (len as u64) * 4;
    let bindings = vec![
        binding_desc(target, 0, "craft_weights", bytes, BufferAccess::ReadWrite, true),
        binding_desc(target, 1, "epoch_anchor_ro", bytes, BufferAccess::ReadOnly, true),
        binding_desc(target, 2, "grad_in", bytes, BufferAccess::ReadOnly, false),
        binding_desc(target, 3, "fisher_diag_ro", bytes, BufferAccess::ReadOnly, true),
    ];
    let desc = finalize_dispatch(
        SomaKernelKind::FnordsRecover,
        target,
        [64, 1, 1],
        [div_ceil_u32(len, 64), 1, 1],
        vec![len, lr.to_bits(), lambda.to_bits(), clip_val.to_bits()],
        bindings,
        0,
    );
    desc.validate()?;
    Ok(desc)
}
