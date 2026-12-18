// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `sexgpu-nv`, the NVIDIA GPU service (stage N4b of
//! docs/handoff/NVIDIA_GSP_BRINGUP_2026_11_19.md): what BOOT hands it.
//!
//! BOOT starts it only when the boot entry lists its module ("SexOS with NVIDIA GPU").
//! It then leaves the NVIDIA GPU powered (no D3 park) and leases it here instead of
//! to Display: a view of all of BAR0, the memory and bus-master command bits, one DMA
//! pool for GSP-RM's boot, and the firmware pack (a boot module) read only.

/// Fixed domain id, after Cufflinks (52).
pub const GPU_PD: u32 = 53;
/// Core organ: the display stack this service will feed (sexdisplay holds key 1).
pub const GPU_KEY: u8 = 1;
/// Boot module names.
pub const SERVICE_MODULE: &str = "/sexgpu-nv";
/// An 8.3 name: installed systems keep it on the EFI system partition
/// (`/EFI/SEXOS/NVGSP.PAK`), where SexOS writes short names only.
pub const FIRMWARE_MODULE: &str = "NVGSP.PAK";
/// The GPU's lease (also `sex_hwdb::manifest::GPU`'s slot).
pub const SLOT: u64 = 16;
/// The DMA pool: the service's ordinary pool slot.
pub const SLOT_DMA: u64 = crate::SLOT_DMA_REGION;
pub const SLOT_FIRMWARE: u64 = 24;
/// All of BAR0 on Turing to Ada.
pub const REGISTER_BYTES: u64 = 16 << 20;
pub const DMA_REGION_ID: u32 = 0x4500;
/// GSP-RM 535's boot takes about 39 MiB of GPU-visible memory (the image alone is
/// 36 MiB); the rest is room for the message queues and the first RM objects.
pub const DMA_BYTES: u64 = 64 << 20;
pub const FIRMWARE_REGION_ID: u32 = 0x4501;
/// SYS_IDENTITY query: the GPU's BAR0, BAR1 and BAR3 bus addresses and its bus/devfn,
/// which GSP-RM must be told (`GSP_SET_SYSTEM_INFO`). Answers only an NVIDIA GPU lease.
pub const QUERY_BARS: u64 = 3;

/// What [`bars`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bars { pub bar0: u64, pub bar1: u64, pub bar3: u64, pub bus: u8, pub devfn: u8 }

/// The held GPU's BAR addresses and location.
#[cfg(target_arch = "x86_64")]
pub fn bars(slot: u64) -> Result<Bars, u64> {
    let (status, a, b, c, d): (u64, u64, u64, u64, u64);
    unsafe { core::arch::asm!("syscall",
        inlateout("rax") crate::pci_command::SYS_IDENTITY => status, in("rdi") slot,
        inlateout("rsi") QUERY_BARS => a, inlateout("rdx") 0u64 => b,
        inlateout("r10") 0u64 => c, inlateout("r8") 0u64 => d,
        out("rcx") _, out("r11") _, options(nostack)); }
    if status != 0 { return Err(status); }
    if a == 0 || d > 0xffff { return Err(crate::pci_command::IO); }
    Ok(Bars { bar0: a, bar1: b, bar3: c, bus: (d >> 8) as u8, devfn: d as u8 })
}

// ── Zero-Copy Compute & DMA Ring IPC Contract (`sexgpu-nv`) ─────────────────

/// Wire protocol version packed into [`GpuComputeReq::version`].
pub const GPU_COMPUTE_WIRE_VERSION: u8 = 1;

/// Exact packed byte size of [`GpuComputeReq`] (matches 3 x `u64` PDX registers).
pub const GPU_COMPUTE_REQ_SIZE: usize = 24;
/// Required alignment of [`GpuComputeReq`] in `sex-pku-arena` / `SYS_DMA` slabs.
pub const GPU_COMPUTE_REQ_ALIGN: usize = 8;

/// Exact packed byte size of [`GpuFenceReply`].
pub const GPU_FENCE_REPLY_SIZE: usize = 16;
/// Required alignment of [`GpuFenceReply`] in `sex-pku-arena` / `SYS_DMA` slabs.
pub const GPU_FENCE_REPLY_ALIGN: usize = 8;

/// Size and required GPU virtual address alignment of an Ampere `QMD_V03_00` descriptor.
pub const GPU_QMD_SIZE: usize = 256;
pub const GPU_QMD_ALIGN: u64 = 256;
/// Minimum GPU VA alignment for `0xC7B5` linear DMA copies (`OFFSET_IN` / `OFFSET_OUT`).
pub const GPU_DMA_COPY_ALIGN: u64 = 4;
/// Page alignment for `SYS_DMA` / `sex-pku-arena` backing slabs.
pub const GPU_DMA_SLAB_ALIGN: u64 = 4096;

/// Inclusive 40-bit GPU VA limit (`< 1 TiB`, required by `SEND_PCAS_A` / `GPFIFO` / `RELEASE0`).
pub const GPU_VA_MAX_40BIT: u64 = (1u64 << 40) - 1;
/// Inclusive 49-bit GPU VA limit (Ampere GMMU v2).
pub const GPU_VA_MAX_49BIT: u64 = (1u64 << 49) - 1;

/// Maximum byte length of a single `0xC7B5` DMA copy request (matches `dma_lend::WINDOW_BYTES`).
pub const GPU_MAX_DMA_COPY_BYTES: u32 = 128 * 1024 * 1024;
/// Maximum number of chained QMDs in one `SubmitComputeChain` request.
pub const GPU_MAX_COMPUTE_CHAIN_LEN: u32 = 64;
/// Bitmask for the 48-bit fence sequence carried inside a single-`u64` `PDX_REPLY` word.
pub const GPU_FENCE_SEQ_MASK_48: u64 = (1u64 << 48) - 1;

/// PDX opcode: enqueue a `QMD_V03_00` compute chain (`GpuComputeOp::SubmitComputeChain`).
pub const OP_GPU_COMPUTE_SUBMIT: u64 = 0x4E56_4331;
/// PDX opcode: enqueue a `0xC7B5` linear DMA copy (`GpuComputeOp::DmaCopy`).
pub const OP_GPU_DMA_COPY: u64 = 0x4E56_4332;
/// PDX opcode: flush queued ring entries (`USERD.GP_PUT` + single doorbell) (`GpuComputeOp::FlushBatch`).
pub const OP_GPU_FLUSH_BATCH: u64 = 0x4E56_4333;
/// PDX opcode: non-blocking poll of a 64-bit completion fence (`GpuComputeOp::PollFence`).
pub const OP_GPU_POLL_FENCE: u64 = 0x4E56_4334;
/// PDX opcode: register a 4 KiB page-aligned `(bus_addr, len_bytes, flags)` IOMMU-lent
/// buffer in the GPU's dynamic GMMU v2 VA window (`GpuSlabOp::Map`).
pub const OP_GPU_MAP_SLAB: u64 = 0x4E56_4335;
/// PDX opcode: unmap a dynamic slab by `(slab_id, generation)` and invalidate GPU TLBs
/// (`GpuSlabOp::Unmap`).
pub const OP_GPU_UNMAP_SLAB: u64 = 0x4E56_4336;
/// PDX opcode: stage/submit a pre-mapped Ozaki `QmdV03_00` chain referencing mapped
/// slab GPU VAs (`GpuComputeOp::OzakiStage`).
pub const OP_GPU_OZAKI_STAGE: u64 = 0x4E56_4337;

/// Exact packed byte size of [`GpuSlabMapReq`] (matches 3 x `u64` PDX registers).
pub const GPU_SLAB_MAP_REQ_SIZE: usize = 24;
/// Required alignment of [`GpuSlabMapReq`] in `sex-pku-arena` / `SYS_DMA` slabs.
pub const GPU_SLAB_MAP_REQ_ALIGN: usize = 8;

/// Exact packed byte size of [`GpuSlabReply`].
pub const GPU_SLAB_REPLY_SIZE: usize = 16;
/// Required alignment of [`GpuSlabReply`] in `sex-pku-arena` / `SYS_DMA` slabs.
pub const GPU_SLAB_REPLY_ALIGN: usize = 8;

/// Exact packed byte size of [`GpuOzakiStageMeta`] (matches 3 x `u64` PDX registers).
pub const GPU_OZAKI_STAGE_META_SIZE: usize = 24;
/// Required alignment of [`GpuOzakiStageMeta`].
pub const GPU_OZAKI_STAGE_META_ALIGN: usize = 8;

/// Maximum byte length of a single dynamic IOMMU-lent GPU slab (`128 MiB`, matches `dma_lend::WINDOW_BYTES`).
pub const GPU_MAX_SLAB_BYTES: u32 = GPU_MAX_DMA_COPY_BYTES;
/// Inclusive 52-bit physical/IOMMU bus address limit (matches `memory_region::PHYSICAL_END - 1`).
pub const GPU_BUS_ADDR_MAX_52BIT: u64 = (1u64 << 52) - 1;

/// Base of `sexgpu-nv`'s dynamic slab GPU VA window (`128 GiB`, inside 40-bit VA space).
pub const GPU_DYNAMIC_SLAB_VA_BASE: u64 = 0x0000_0020_0000_0000;
/// Exclusive upper bound of `sexgpu-nv`'s dynamic slab GPU VA window (`256 GiB`, `< 1 TiB`).
pub const GPU_DYNAMIC_SLAB_VA_LIMIT: u64 = 0x0000_0040_0000_0000;

/// Reserved GPU virtual address and size (`64 KiB`) for SM86 SASS kernel code pages.
pub const GPU_SM86_CODE_VA: u64 = 0x0000_0010_0040_0000;
pub const GPU_SM86_CODE_BYTES: usize = 64 * 1024;

/// Maximum number of concurrently mapped dynamic GPU slabs (`0..128`, fits 8-bit PDX reply `slab_id`).
pub const GPU_SLAB_MAX_SLOTS: u16 = 128;
/// Bitmask for the 20-bit monotonic generation tag carried in a single-`u64` `PDX_REPLY` word.
pub const GPU_SLAB_GEN_MASK_20: u32 = (1u32 << 20) - 1;
/// Bitmask for the 28-bit 4 KiB-aligned GPU PFN (`< 1 TiB`) carried in `PDX_REPLY`.
pub const GPU_SLAB_PFN_MASK_28: u64 = (1u64 << 28) - 1;

/// Allow GPU read access to the mapped IOMMU-lent slab.
pub const GPU_SLAB_FLAG_READ: u8 = 1 << 0;
/// Allow GPU write access to the mapped IOMMU-lent slab.
pub const GPU_SLAB_FLAG_WRITE: u8 = 1 << 1;
/// Bypass GPU L2 cache (`ENTRY_VOLATILE`; required for coherent host/sysmem visibility).
pub const GPU_SLAB_FLAG_VOLATILE: u8 = 1 << 2;
/// Require a `< 1 TiB` (40-bit) GPU VA for `QmdV03_00` / semaphore / `GPFIFO` descriptors.
pub const GPU_SLAB_FLAG_VA_40BIT: u8 = 1 << 3;
/// Bitmask of all defined [`GpuSlabMapReq::flags`] bits.
pub const GPU_SLAB_FLAGS_VALID: u8 =
    GPU_SLAB_FLAG_READ | GPU_SLAB_FLAG_WRITE | GPU_SLAB_FLAG_VOLATILE | GPU_SLAB_FLAG_VA_40BIT;

/// Flush the submission batch immediately (`USERD.GP_PUT` + BAR0 doorbell) after enqueuing.
pub const GPU_REQ_FLAG_FLUSH: u8 = 1 << 0;
/// Source descriptor / slab lives in a `sex-pku-arena` sealed arena (`pku_key` in `1..=15`).
pub const GPU_REQ_FLAG_PKU_SEALED: u8 = 1 << 1;
/// Source/destination VAs refer to `SYS_DMA` / GPU VA slabs mapped in the GPU's VA space.
pub const GPU_REQ_FLAG_SYS_DMA_SLAB: u8 = 1 << 2;
/// Bitmask of all defined [`GpuComputeReq::flags`] bits.
pub const GPU_REQ_FLAGS_VALID: u8 =
    GPU_REQ_FLAG_FLUSH | GPU_REQ_FLAG_PKU_SEALED | GPU_REQ_FLAG_SYS_DMA_SLAB;

/// `GpuFenceReply` status codes (carried in bits `63:56` of `PDX_REPLY` word).
pub const GPU_REPLY_OK: u8 = 0;
pub const GPU_REPLY_ERR_NOT_READY: u8 = 1;
pub const GPU_REPLY_ERR_INVALID_REQ: u8 = 2;
pub const GPU_REPLY_ERR_BAD_ALIGNMENT: u8 = 3;
pub const GPU_REPLY_ERR_BAD_VA: u8 = 4;
pub const GPU_REPLY_ERR_BAD_LENGTH: u8 = 5;
pub const GPU_REPLY_ERR_RING_FULL: u8 = 6;
pub const GPU_REPLY_ERR_INVALID_QMD: u8 = 7;
pub const GPU_REPLY_ERR_SLAB_TABLE_FULL: u8 = 8;
pub const GPU_REPLY_ERR_SLAB_NOT_FOUND: u8 = 9;
pub const GPU_REPLY_ERR_SLAB_PERMISSION: u8 = 10;
pub const GPU_REPLY_ERR_SLAB_OVERLAP: u8 = 11;
pub const GPU_REPLY_ERR_SLAB_BUSY: u8 = 12;
pub const GPU_REPLY_ERR_UNSUPPORTED: u8 = 0xFF;

/// Validation / decoding errors for [`GpuComputeReq`] and [`GpuFenceReply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuComputeError {
    UnsupportedOpcode,
    InvalidVersion,
    InvalidRequest,
    UnknownFlags,
    InvalidPkuKey,
    UnalignedAddress,
    GpuVaOutOfBounds,
    InvalidLength,
    ReservedBitsNonZero,
    BufferTooSmall,
}

/// Zero-copy GPU compute / DMA operation selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuComputeOp {
    /// Enqueue a `QMD_V03_00` compute dispatch or `DEPENDENT_QMD0` chain from a slab.
    SubmitComputeChain = 1,
    /// Enqueue a `0xC7B5` linear DMA copy between GPU-visible VA slabs.
    DmaCopy = 2,
    /// Flush queued operations across domains (`USERD.GP_PUT` + single doorbell kick).
    FlushBatch = 3,
    /// Poll monotonic 64-bit completion fence `src_va_or_seq`.
    PollFence = 4,
    /// Stage/submit a pre-mapped Ozaki `QmdV03_00` chain referencing mapped slab GPU VAs.
    OzakiStage = 5,
}

impl GpuComputeOp {
    #[inline]
    pub const fn from_opcode(opcode: u64) -> Option<Self> {
        match opcode {
            OP_GPU_COMPUTE_SUBMIT => Some(Self::SubmitComputeChain),
            OP_GPU_DMA_COPY => Some(Self::DmaCopy),
            OP_GPU_FLUSH_BATCH => Some(Self::FlushBatch),
            OP_GPU_POLL_FENCE => Some(Self::PollFence),
            OP_GPU_OZAKI_STAGE => Some(Self::OzakiStage),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_opcode(self) -> u64 {
        match self {
            Self::SubmitComputeChain => OP_GPU_COMPUTE_SUBMIT,
            Self::DmaCopy => OP_GPU_DMA_COPY,
            Self::FlushBatch => OP_GPU_FLUSH_BATCH,
            Self::PollFence => OP_GPU_POLL_FENCE,
            Self::OzakiStage => OP_GPU_OZAKI_STAGE,
        }
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::SubmitComputeChain),
            2 => Some(Self::DmaCopy),
            3 => Some(Self::FlushBatch),
            4 => Some(Self::PollFence),
            5 => Some(Self::OzakiStage),
            _ => None,
        }
    }
}

/// Compact 24-byte (`3 x u64`), 8-byte-aligned zero-copy GPU compute/DMA IPC request.
///
/// Packs identically into `PDX_CALL` registers `(arg0, arg1, arg2)` and `sex-pku-arena` /
/// `SYS_DMA` command slabs with zero heap allocations and zero implicit padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuComputeReq {
    /// Source GPU/bus VA (`SubmitComputeChain`, `DmaCopy`) or fence sequence (`PollFence`).
    pub src_va_or_seq: u64,
    /// Destination GPU/bus VA (`DmaCopy`) or optional `sex-pku-arena`/slab base (`0` if unused).
    pub dst_va: u64,
    /// Transfer byte length (`DmaCopy`) or QMD chain length (`SubmitComputeChain`).
    pub len_or_count: u32,
    /// Bitmask of `GPU_REQ_FLAG_*`.
    pub flags: u8,
    /// `sex-pku-arena` PKU key (`1..=15` when `GPU_REQ_FLAG_PKU_SEALED` is set, else `0`).
    pub pku_key: u8,
    /// Operation code.
    pub op: GpuComputeOp,
    /// Wire protocol version (`GPU_COMPUTE_WIRE_VERSION`).
    pub version: u8,
}

impl GpuComputeReq {
    /// Construct a `SubmitComputeChain` request targeting a 256-byte-aligned GPU/slab QMD VA.
    pub const fn submit_compute(qmd_gpu_va: u64, qmd_count: u32, flags: u8, pku_key: u8) -> Self {
        Self {
            src_va_or_seq: qmd_gpu_va,
            dst_va: 0,
            len_or_count: qmd_count,
            flags,
            pku_key,
            op: GpuComputeOp::SubmitComputeChain,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Construct a `DmaCopy` request (`src_gpu_va -> dst_gpu_va`, `bytes`).
    pub const fn dma_copy(src_gpu_va: u64, dst_gpu_va: u64, bytes: u32, flags: u8) -> Self {
        Self {
            src_va_or_seq: src_gpu_va,
            dst_va: dst_gpu_va,
            len_or_count: bytes,
            flags,
            pku_key: 0,
            op: GpuComputeOp::DmaCopy,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Construct a `FlushBatch` request.
    pub const fn flush_batch() -> Self {
        Self {
            src_va_or_seq: 0,
            dst_va: 0,
            len_or_count: 0,
            flags: 0,
            pku_key: 0,
            op: GpuComputeOp::FlushBatch,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Construct a non-blocking `PollFence` request for `fence_seq`.
    pub const fn poll_fence(fence_seq: u64) -> Self {
        Self {
            src_va_or_seq: fence_seq,
            dst_va: 0,
            len_or_count: 0,
            flags: 0,
            pku_key: 0,
            op: GpuComputeOp::PollFence,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Construct an `OzakiStage` request targeting a pre-mapped `QmdV03_00` chain in a mapped slab.
    pub const fn ozaki_stage(
        qmd_chain_gpu_va: u64,
        io_slab_gpu_va: u64,
        slice_count: u32,
        flags: u8,
        pku_key: u8,
    ) -> Self {
        Self {
            src_va_or_seq: qmd_chain_gpu_va,
            dst_va: io_slab_gpu_va,
            len_or_count: slice_count,
            flags,
            pku_key,
            op: GpuComputeOp::OzakiStage,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Validate wire version, flags, PKU key, address alignment, GPU VA bounds, and lengths.
    pub const fn validate(&self) -> Result<(), GpuComputeError> {
        if self.version != GPU_COMPUTE_WIRE_VERSION {
            return Err(GpuComputeError::InvalidVersion);
        }
        if (self.flags & !GPU_REQ_FLAGS_VALID) != 0 {
            return Err(GpuComputeError::UnknownFlags);
        }
        if (self.flags & GPU_REQ_FLAG_PKU_SEALED) != 0 {
            if self.pku_key < 1 || self.pku_key > 15 {
                return Err(GpuComputeError::InvalidPkuKey);
            }
        } else if self.pku_key != 0 {
            return Err(GpuComputeError::InvalidPkuKey);
        }

        match self.op {
            GpuComputeOp::SubmitComputeChain | GpuComputeOp::OzakiStage => {
                if self.len_or_count == 0 || self.len_or_count > GPU_MAX_COMPUTE_CHAIN_LEN {
                    return Err(GpuComputeError::InvalidLength);
                }
                if matches!(self.op, GpuComputeOp::OzakiStage) && self.src_va_or_seq == 0 {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                }
                if (self.src_va_or_seq & (GPU_QMD_ALIGN - 1)) != 0 {
                    return Err(GpuComputeError::UnalignedAddress);
                }
                let span = (self.len_or_count as u64) * (GPU_QMD_SIZE as u64);
                let Some(end) = self.src_va_or_seq.checked_add(span - 1) else {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                };
                if end > GPU_VA_MAX_40BIT {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                }
                if self.dst_va != 0 {
                    if (self.dst_va & 0x7) != 0 {
                        return Err(GpuComputeError::UnalignedAddress);
                    }
                    if self.dst_va > GPU_VA_MAX_49BIT {
                        return Err(GpuComputeError::GpuVaOutOfBounds);
                    }
                }
                Ok(())
            }
            GpuComputeOp::DmaCopy => {
                if self.len_or_count == 0 || self.len_or_count > GPU_MAX_DMA_COPY_BYTES {
                    return Err(GpuComputeError::InvalidLength);
                }
                if ((self.src_va_or_seq | self.dst_va) & (GPU_DMA_COPY_ALIGN - 1)) != 0 {
                    return Err(GpuComputeError::UnalignedAddress);
                }
                let len_m1 = (self.len_or_count as u64) - 1;
                let Some(src_end) = self.src_va_or_seq.checked_add(len_m1) else {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                };
                let Some(dst_end) = self.dst_va.checked_add(len_m1) else {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                };
                if src_end > GPU_VA_MAX_49BIT || dst_end > GPU_VA_MAX_49BIT {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                }
                Ok(())
            }
            GpuComputeOp::FlushBatch => {
                if self.src_va_or_seq != 0 || self.dst_va != 0 || self.len_or_count != 0 {
                    return Err(GpuComputeError::ReservedBitsNonZero);
                }
                Ok(())
            }
            GpuComputeOp::PollFence => {
                if self.dst_va != 0 || self.len_or_count != 0 {
                    return Err(GpuComputeError::ReservedBitsNonZero);
                }
                Ok(())
            }
        }
    }

    /// Validate and encode into `(opcode, [arg0, arg1, arg2])` for `sex_pdx::pdx_call`.
    pub const fn encode_pdx(&self) -> Result<(u64, [u64; 3]), GpuComputeError> {
        match self.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let word2 = (self.len_or_count as u64)
            | ((self.flags as u64) << 32)
            | ((self.pku_key as u64) << 40)
            | ((self.op as u64) << 48)
            | ((self.version as u64) << 56);
        Ok((self.op.to_opcode(), [self.src_va_or_seq, self.dst_va, word2]))
    }

    /// Decode and validate a `PdxMessage` (`type_id`, `[arg0, arg1, arg2]`).
    pub const fn decode_pdx(opcode: u64, words: [u64; 3]) -> Result<Self, GpuComputeError> {
        let Some(op) = GpuComputeOp::from_opcode(opcode) else {
            return Err(GpuComputeError::UnsupportedOpcode);
        };
        let word2 = words[2];
        let version = (word2 >> 56) as u8;
        let wire_op = ((word2 >> 48) & 0xff) as u8;
        if wire_op != 0 && wire_op != (op as u8) {
            return Err(GpuComputeError::InvalidRequest);
        }
        let req = Self {
            src_va_or_seq: words[0],
            dst_va: words[1],
            len_or_count: word2 as u32,
            flags: ((word2 >> 32) & 0xff) as u8,
            pku_key: ((word2 >> 40) & 0xff) as u8,
            op,
            version,
        };
        match req.validate() {
            Ok(()) => Ok(req),
            Err(e) => Err(e),
        }
    }

    /// Serialize into a 24-byte little-endian slab record.
    pub fn to_bytes(&self) -> Result<[u8; GPU_COMPUTE_REQ_SIZE], GpuComputeError> {
        let (_, words) = self.encode_pdx()?;
        let mut out = [0u8; GPU_COMPUTE_REQ_SIZE];
        out[0..8].copy_from_slice(&words[0].to_le_bytes());
        out[8..16].copy_from_slice(&words[1].to_le_bytes());
        out[16..24].copy_from_slice(&words[2].to_le_bytes());
        Ok(out)
    }

    /// Deserialize and validate from a 24-byte little-endian slab record.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuComputeError> {
        if bytes.len() < GPU_COMPUTE_REQ_SIZE {
            return Err(GpuComputeError::BufferTooSmall);
        }
        let w0 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let w1 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let w2 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let Some(op) = GpuComputeOp::from_u8(((w2 >> 48) & 0xff) as u8) else {
            return Err(GpuComputeError::UnsupportedOpcode);
        };
        Self::decode_pdx(op.to_opcode(), [w0, w1, w2])
    }

    /// Issue this request synchronously via `PDX_CALL` on capability `slot` and decode [`GpuFenceReply`].
    pub fn call(&self, slot: u64) -> Result<GpuFenceReply, u64> {
        let Ok((opcode, [a0, a1, a2])) = self.encode_pdx() else {
            return Err(crate::pci_command::IO);
        };
        let raw = crate::pdx_call_checked(slot, opcode, a0, a1, a2)?;
        Ok(GpuFenceReply::from_pdx_word(raw))
    }
}

/// Compact 16-byte, 8-byte-aligned reply descriptor for `PDX_REPLY` / fence queries.
///
/// Encodes losslessly into a single 64-bit `PDX_REPLY` word (`status[63:56]`,
/// `completed[55]`, `fence_seq[47:0]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFenceReply {
    /// `GPU_REPLY_OK` (`0`) or `GPU_REPLY_ERR_*`.
    pub status: u8,
    /// `true` when the requested or latest fence has completed on the GPU.
    pub completed: bool,
    pub _reserved: [u8; 6],
    /// Monotonic 64-bit fence sequence (truncated to 48 bits on single-`u64` `PDX_REPLY`).
    pub fence_seq: u64,
}

impl GpuFenceReply {
    pub const fn ok(fence_seq: u64, completed: bool) -> Self {
        Self {
            status: GPU_REPLY_OK,
            completed,
            _reserved: [0; 6],
            fence_seq,
        }
    }

    pub const fn err(status: u8) -> Self {
        let code = if status == GPU_REPLY_OK { GPU_REPLY_ERR_INVALID_REQ } else { status };
        Self {
            status: code,
            completed: false,
            _reserved: [0; 6],
            fence_seq: 0,
        }
    }

    #[inline]
    pub const fn is_ok(&self) -> bool {
        self.status == GPU_REPLY_OK
    }

    /// Pack into a single 64-bit `PDX_REPLY` word.
    #[inline]
    pub const fn to_pdx_word(&self) -> u64 {
        ((self.status as u64) << 56)
            | (if self.completed { 1u64 << 55 } else { 0 })
            | (self.fence_seq & GPU_FENCE_SEQ_MASK_48)
    }

    /// Unpack from a single 64-bit `PDX_REPLY` word.
    #[inline]
    pub const fn from_pdx_word(word: u64) -> Self {
        Self {
            status: ((word >> 56) & 0xff) as u8,
            completed: ((word >> 55) & 1) != 0,
            _reserved: [0; 6],
            fence_seq: word & GPU_FENCE_SEQ_MASK_48,
        }
    }

    /// Serialize into a 16-byte little-endian slab record (retains full 64-bit `fence_seq`).
    pub fn to_bytes(&self) -> [u8; GPU_FENCE_REPLY_SIZE] {
        let mut out = [0u8; GPU_FENCE_REPLY_SIZE];
        out[0] = self.status;
        out[1] = self.completed as u8;
        out[8..16].copy_from_slice(&self.fence_seq.to_le_bytes());
        out
    }

    /// Deserialize from a 16-byte little-endian slab record.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuComputeError> {
        if bytes.len() < GPU_FENCE_REPLY_SIZE {
            return Err(GpuComputeError::BufferTooSmall);
        }
        let status = bytes[0];
        let completed = match bytes[1] {
            0 => false,
            1 => true,
            _ => return Err(GpuComputeError::InvalidRequest),
        };
        if bytes[2..8] != [0; 6] {
            return Err(GpuComputeError::ReservedBitsNonZero);
        }
        let fence_seq = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        Ok(Self {
            status,
            completed,
            _reserved: [0; 6],
            fence_seq,
        })
    }
}

const _: () = assert!(core::mem::size_of::<GpuComputeReq>() == GPU_COMPUTE_REQ_SIZE);
const _: () = assert!(core::mem::align_of::<GpuComputeReq>() == GPU_COMPUTE_REQ_ALIGN);
const _: () = assert!(core::mem::size_of::<GpuFenceReply>() == GPU_FENCE_REPLY_SIZE);
const _: () = assert!(core::mem::align_of::<GpuFenceReply>() == GPU_FENCE_REPLY_ALIGN);

// ── Dynamic IOMMU Slab Mapping & Ozaki Stage Wire Contract ──────────────────

/// Dynamic GPU GMMU slab mapping operation selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuSlabOp {
    /// Map a 4 KiB-aligned IOMMU-lent `(bus_addr, len_bytes, flags)` range into GPU VA space.
    Map = 5,
    /// Unmap a previously mapped dynamic slab by `(slab_id, generation)` and invalidate TLBs.
    Unmap = 6,
}

impl GpuSlabOp {
    #[inline]
    pub const fn from_opcode(opcode: u64) -> Option<Self> {
        match opcode {
            OP_GPU_MAP_SLAB => Some(Self::Map),
            OP_GPU_UNMAP_SLAB => Some(Self::Unmap),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_opcode(self) -> u64 {
        match self {
            Self::Map => OP_GPU_MAP_SLAB,
            Self::Unmap => OP_GPU_UNMAP_SLAB,
        }
    }

    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            5 => Some(Self::Map),
            6 => Some(Self::Unmap),
            _ => None,
        }
    }
}

/// Compact 24-byte (`3 x u64`), 8-byte-aligned request for [`OP_GPU_MAP_SLAB`] / [`OP_GPU_UNMAP_SLAB`].
///
/// Packs into `PDX_CALL` registers `(arg0, arg1, arg2)` with zero heap allocations and
/// zero implicit padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSlabMapReq {
    /// 4 KiB-aligned IOMMU-lent bus address (`Map`), or `0` (`Unmap`).
    pub bus_addr: u64,
    /// Non-zero 4 KiB-aligned byte length `<= GPU_MAX_SLAB_BYTES` (`Map`), or `0` (`Unmap`).
    pub len_bytes: u32,
    /// Non-zero monotonic generation tag (`Unmap`), or `0` (`Map`).
    pub generation: u32,
    /// Allocated dynamic slab slot ID (`Unmap`), or `0` (`Map`).
    pub slab_id: u16,
    /// Reserved for future ABI use (must be `0`).
    pub _reserved0: u16,
    /// Bitmask of `GPU_SLAB_FLAG_*` (`Map`), or `0` (`Unmap`).
    pub flags: u8,
    /// Reserved for future ABI use (must be `0`).
    pub _reserved1: u8,
    /// Slab operation (`Map` or `Unmap`).
    pub op: GpuSlabOp,
    /// Wire protocol version (`GPU_COMPUTE_WIRE_VERSION`).
    pub version: u8,
}

impl GpuSlabMapReq {
    /// Construct an [`OP_GPU_MAP_SLAB`] request for a 4 KiB-aligned IOMMU-lent buffer.
    pub const fn map(bus_addr: u64, len_bytes: u32, flags: u8) -> Self {
        Self {
            bus_addr,
            len_bytes,
            generation: 0,
            slab_id: 0,
            _reserved0: 0,
            flags,
            _reserved1: 0,
            op: GpuSlabOp::Map,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Construct an [`OP_GPU_UNMAP_SLAB`] request by `(slab_id, generation)`.
    pub const fn unmap(slab_id: u16, generation: u32) -> Self {
        Self {
            bus_addr: 0,
            len_bytes: 0,
            generation,
            slab_id,
            _reserved0: 0,
            flags: 0,
            _reserved1: 0,
            op: GpuSlabOp::Unmap,
            version: GPU_COMPUTE_WIRE_VERSION,
        }
    }

    /// Strictly validate version, reserved fields, alignment, bounded length, bus bounds, and flags.
    pub const fn validate(&self) -> Result<(), GpuComputeError> {
        if self.version != GPU_COMPUTE_WIRE_VERSION {
            return Err(GpuComputeError::InvalidVersion);
        }
        if self._reserved0 != 0 || self._reserved1 != 0 {
            return Err(GpuComputeError::ReservedBitsNonZero);
        }

        match self.op {
            GpuSlabOp::Map => {
                if self.slab_id != 0 || self.generation != 0 {
                    return Err(GpuComputeError::ReservedBitsNonZero);
                }
                if (self.flags & !GPU_SLAB_FLAGS_VALID) != 0 {
                    return Err(GpuComputeError::UnknownFlags);
                }
                if (self.flags & (GPU_SLAB_FLAG_READ | GPU_SLAB_FLAG_WRITE)) == 0 {
                    return Err(GpuComputeError::InvalidRequest);
                }
                if self.len_bytes == 0
                    || self.len_bytes > GPU_MAX_SLAB_BYTES
                    || ((self.len_bytes as u64) & (GPU_DMA_SLAB_ALIGN - 1)) != 0
                {
                    return Err(GpuComputeError::InvalidLength);
                }
                if self.bus_addr == 0 {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                }
                if (self.bus_addr & (GPU_DMA_SLAB_ALIGN - 1)) != 0 {
                    return Err(GpuComputeError::UnalignedAddress);
                }
                let Some(end) = self.bus_addr.checked_add((self.len_bytes as u64) - 1) else {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                };
                if end > GPU_BUS_ADDR_MAX_52BIT {
                    return Err(GpuComputeError::GpuVaOutOfBounds);
                }
                Ok(())
            }
            GpuSlabOp::Unmap => {
                if self.bus_addr != 0 || self.len_bytes != 0 {
                    return Err(GpuComputeError::ReservedBitsNonZero);
                }
                if self.flags != 0 {
                    return Err(GpuComputeError::UnknownFlags);
                }
                if self.slab_id >= GPU_SLAB_MAX_SLOTS {
                    return Err(GpuComputeError::InvalidRequest);
                }
                if self.generation == 0 || self.generation > GPU_SLAB_GEN_MASK_20 {
                    return Err(GpuComputeError::InvalidRequest);
                }
                Ok(())
            }
        }
    }

    /// Validate and encode into `(opcode, [arg0, arg1, arg2])` for `sex_pdx::pdx_call`.
    pub const fn encode_pdx(&self) -> Result<(u64, [u64; 3]), GpuComputeError> {
        match self.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let word1 = (self.len_bytes as u64) | ((self.generation as u64) << 32);
        let word2 = (self.slab_id as u64)
            | ((self._reserved0 as u64) << 16)
            | ((self.flags as u64) << 32)
            | ((self._reserved1 as u64) << 40)
            | ((self.op as u64) << 48)
            | ((self.version as u64) << 56);
        Ok((self.op.to_opcode(), [self.bus_addr, word1, word2]))
    }

    /// Decode and validate a `PdxMessage` (`type_id`, `[arg0, arg1, arg2]`).
    pub const fn decode_pdx(opcode: u64, words: [u64; 3]) -> Result<Self, GpuComputeError> {
        let Some(op) = GpuSlabOp::from_opcode(opcode) else {
            return Err(GpuComputeError::UnsupportedOpcode);
        };
        let word1 = words[1];
        let word2 = words[2];
        let version = (word2 >> 56) as u8;
        let wire_op = ((word2 >> 48) & 0xff) as u8;
        if wire_op != 0 && wire_op != (op as u8) {
            return Err(GpuComputeError::InvalidRequest);
        }
        let req = Self {
            bus_addr: words[0],
            len_bytes: word1 as u32,
            generation: (word1 >> 32) as u32,
            slab_id: word2 as u16,
            _reserved0: ((word2 >> 16) & 0xffff) as u16,
            flags: ((word2 >> 32) & 0xff) as u8,
            _reserved1: ((word2 >> 40) & 0xff) as u8,
            op,
            version,
        };
        match req.validate() {
            Ok(()) => Ok(req),
            Err(e) => Err(e),
        }
    }

    /// Serialize into a 24-byte little-endian slab record.
    pub fn to_bytes(&self) -> Result<[u8; GPU_SLAB_MAP_REQ_SIZE], GpuComputeError> {
        let (_, words) = self.encode_pdx()?;
        let mut out = [0u8; GPU_SLAB_MAP_REQ_SIZE];
        out[0..8].copy_from_slice(&words[0].to_le_bytes());
        out[8..16].copy_from_slice(&words[1].to_le_bytes());
        out[16..24].copy_from_slice(&words[2].to_le_bytes());
        Ok(out)
    }

    /// Deserialize and validate from a 24-byte little-endian slab record.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuComputeError> {
        if bytes.len() < GPU_SLAB_MAP_REQ_SIZE {
            return Err(GpuComputeError::BufferTooSmall);
        }
        let w0 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let w1 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let w2 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let Some(op) = GpuSlabOp::from_u8(((w2 >> 48) & 0xff) as u8) else {
            return Err(GpuComputeError::UnsupportedOpcode);
        };
        Self::decode_pdx(op.to_opcode(), [w0, w1, w2])
    }

    /// Issue this request synchronously via `PDX_CALL` on capability `slot` and decode [`GpuSlabReply`].
    pub fn call(&self, slot: u64) -> Result<GpuSlabReply, u64> {
        let Ok((opcode, [a0, a1, a2])) = self.encode_pdx() else {
            return Err(crate::pci_command::IO);
        };
        let raw = crate::pdx_call_checked(slot, opcode, a0, a1, a2)?;
        Ok(GpuSlabReply::from_pdx_word(raw))
    }
}

/// Compact 16-byte, 8-byte-aligned reply descriptor for [`OP_GPU_MAP_SLAB`] / [`OP_GPU_UNMAP_SLAB`].
///
/// Packs losslessly into a single 64-bit `PDX_REPLY` word for 40-bit 4 KiB-aligned GPU VAs
/// (`status[63:56]`, `slab_id[55:48]`, `generation[47:28]`, `gpu_pfn_4k[27:0]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSlabReply {
    /// `GPU_REPLY_OK` (`0`) or `GPU_REPLY_ERR_*`.
    pub status: u8,
    pub _reserved: u8,
    /// Dynamic slab slot ID (`0..GPU_SLAB_MAX_SLOTS`).
    pub slab_id: u16,
    /// Non-zero generation tag preventing ABA reuse.
    pub generation: u32,
    /// Assigned 4 KiB-aligned GPU VA (`OP_GPU_MAP_SLAB`), or `0` (`OP_GPU_UNMAP_SLAB` / error).
    pub gpu_va: u64,
}

impl GpuSlabReply {
    pub const fn mapped(slab_id: u16, generation: u32, gpu_va: u64) -> Self {
        Self {
            status: GPU_REPLY_OK,
            _reserved: 0,
            slab_id,
            generation,
            gpu_va,
        }
    }

    pub const fn unmapped(slab_id: u16, generation: u32) -> Self {
        Self {
            status: GPU_REPLY_OK,
            _reserved: 0,
            slab_id,
            generation,
            gpu_va: 0,
        }
    }

    pub const fn err(status: u8) -> Self {
        let code = if status == GPU_REPLY_OK { GPU_REPLY_ERR_INVALID_REQ } else { status };
        Self {
            status: code,
            _reserved: 0,
            slab_id: 0,
            generation: 0,
            gpu_va: 0,
        }
    }

    #[inline]
    pub const fn is_ok(&self) -> bool {
        self.status == GPU_REPLY_OK
    }

    /// Pack into a single 64-bit `PDX_REPLY` word (`status[63:56] | slab_id[55:48] | gen[47:28] | pfn[27:0]`).
    #[inline]
    pub const fn to_pdx_word(&self) -> u64 {
        ((self.status as u64) << 56)
            | (((self.slab_id as u64) & 0xff) << 48)
            | (((self.generation as u64) & (GPU_SLAB_GEN_MASK_20 as u64)) << 28)
            | ((self.gpu_va >> 12) & GPU_SLAB_PFN_MASK_28)
    }

    /// Unpack from a single 64-bit `PDX_REPLY` word.
    #[inline]
    pub const fn from_pdx_word(word: u64) -> Self {
        Self {
            status: ((word >> 56) & 0xff) as u8,
            _reserved: 0,
            slab_id: ((word >> 48) & 0xff) as u16,
            generation: ((word >> 28) & (GPU_SLAB_GEN_MASK_20 as u64)) as u32,
            gpu_va: (word & GPU_SLAB_PFN_MASK_28) << 12,
        }
    }

    /// Serialize into a 16-byte little-endian slab record (retains full `slab_id`, `generation`, and `gpu_va`).
    pub fn to_bytes(&self) -> [u8; GPU_SLAB_REPLY_SIZE] {
        let mut out = [0u8; GPU_SLAB_REPLY_SIZE];
        out[0] = self.status;
        out[1] = self._reserved;
        out[2..4].copy_from_slice(&self.slab_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.generation.to_le_bytes());
        out[8..16].copy_from_slice(&self.gpu_va.to_le_bytes());
        out
    }

    /// Deserialize from a 16-byte little-endian slab record.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuComputeError> {
        if bytes.len() < GPU_SLAB_REPLY_SIZE {
            return Err(GpuComputeError::BufferTooSmall);
        }
        if bytes[1] != 0 {
            return Err(GpuComputeError::ReservedBitsNonZero);
        }
        let status = bytes[0];
        let slab_id = u16::from_le_bytes([bytes[2], bytes[3]]);
        let generation = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let gpu_va = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        Ok(Self {
            status,
            _reserved: 0,
            slab_id,
            generation,
            gpu_va,
        })
    }
}

/// Typed batch metadata helper for submitting a pre-mapped Ozaki `QmdV03_00` chain
/// referencing mapped IOMMU-lent slab GPU VAs via [`OP_GPU_OZAKI_STAGE`] (`0x4E56_4337`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuOzakiStageMeta {
    /// 256-byte-aligned 40-bit GPU VA of the head `QmdV03_00` descriptor inside a mapped slab.
    pub qmd_chain_gpu_va: u64,
    /// Optional mapped constant/tensor I/O slab GPU VA (`0` if unused).
    pub io_slab_gpu_va: u64,
    /// Number of active RNS slice QMDs in the chain (`1..=GPU_MAX_COMPUTE_CHAIN_LEN`).
    pub slice_count: u32,
    /// Bitmask of `GPU_REQ_FLAG_*`.
    pub flags: u8,
    /// `sex-pku-arena` PKU key (`1..=15` when `GPU_REQ_FLAG_PKU_SEALED` is set, else `0`).
    pub pku_key: u8,
    /// Reserved bytes (must be `0`).
    pub _reserved: [u8; 2],
}

impl GpuOzakiStageMeta {
    /// Construct Ozaki batch stage metadata for a pre-mapped `QmdV03_00` chain.
    pub const fn new(
        qmd_chain_gpu_va: u64,
        io_slab_gpu_va: u64,
        slice_count: u32,
        flags: u8,
        pku_key: u8,
    ) -> Self {
        Self {
            qmd_chain_gpu_va,
            io_slab_gpu_va,
            slice_count,
            flags,
            pku_key,
            _reserved: [0; 2],
        }
    }

    /// Convert into the canonical [`GpuComputeReq`] (`GpuComputeOp::OzakiStage`).
    #[inline]
    pub const fn to_compute_req(&self) -> GpuComputeReq {
        GpuComputeReq::ozaki_stage(
            self.qmd_chain_gpu_va,
            self.io_slab_gpu_va,
            self.slice_count,
            self.flags,
            self.pku_key,
        )
    }

    /// Validate all fields and slab VA bounds.
    pub const fn validate(&self) -> Result<(), GpuComputeError> {
        if self._reserved[0] != 0 || self._reserved[1] != 0 {
            return Err(GpuComputeError::ReservedBitsNonZero);
        }
        self.to_compute_req().validate()
    }

    /// Validate and encode into `(OP_GPU_OZAKI_STAGE, [arg0, arg1, arg2])`.
    pub const fn encode_pdx(&self) -> Result<(u64, [u64; 3]), GpuComputeError> {
        match self.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.to_compute_req().encode_pdx()
    }

    /// Decode and validate an [`OP_GPU_OZAKI_STAGE`] PDX message.
    pub const fn decode_pdx(opcode: u64, words: [u64; 3]) -> Result<Self, GpuComputeError> {
        if opcode != OP_GPU_OZAKI_STAGE {
            return Err(GpuComputeError::UnsupportedOpcode);
        }
        let req = match GpuComputeReq::decode_pdx(opcode, words) {
            Ok(r) => r,
            Err(e) => return Err(e),
        };
        Ok(Self {
            qmd_chain_gpu_va: req.src_va_or_seq,
            io_slab_gpu_va: req.dst_va,
            slice_count: req.len_or_count,
            flags: req.flags,
            pku_key: req.pku_key,
            _reserved: [0; 2],
        })
    }

    /// Serialize into a 24-byte little-endian metadata record.
    pub fn to_bytes(&self) -> Result<[u8; GPU_OZAKI_STAGE_META_SIZE], GpuComputeError> {
        match self.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.to_compute_req().to_bytes()
    }

    /// Deserialize and validate from a 24-byte little-endian metadata record.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuComputeError> {
        let req = GpuComputeReq::from_bytes(bytes)?;
        if !matches!(req.op, GpuComputeOp::OzakiStage) {
            return Err(GpuComputeError::UnsupportedOpcode);
        }
        Ok(Self {
            qmd_chain_gpu_va: req.src_va_or_seq,
            io_slab_gpu_va: req.dst_va,
            slice_count: req.len_or_count,
            flags: req.flags,
            pku_key: req.pku_key,
            _reserved: [0; 2],
        })
    }

    /// Issue this Ozaki stage request via `PDX_CALL` on capability `slot`.
    pub fn call(&self, slot: u64) -> Result<GpuFenceReply, u64> {
        if self.validate().is_err() {
            return Err(crate::pci_command::IO);
        }
        self.to_compute_req().call(slot)
    }
}

const _: () = assert!(core::mem::size_of::<GpuSlabMapReq>() == GPU_SLAB_MAP_REQ_SIZE);
const _: () = assert!(core::mem::align_of::<GpuSlabMapReq>() == GPU_SLAB_MAP_REQ_ALIGN);
const _: () = assert!(core::mem::size_of::<GpuSlabReply>() == GPU_SLAB_REPLY_SIZE);
const _: () = assert!(core::mem::align_of::<GpuSlabReply>() == GPU_SLAB_REPLY_ALIGN);
const _: () = assert!(core::mem::size_of::<GpuOzakiStageMeta>() == GPU_OZAKI_STAGE_META_SIZE);
const _: () = assert!(core::mem::align_of::<GpuOzakiStageMeta>() == GPU_OZAKI_STAGE_META_ALIGN);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn req_and_reply_roundtrip_pdx_and_bytes() {
        let submit = GpuComputeReq::submit_compute(
            0x0000_0010_0004_0000,
            4,
            GPU_REQ_FLAG_PKU_SEALED | GPU_REQ_FLAG_FLUSH,
            7,
        );
        let (op, words) = submit.encode_pdx().unwrap();
        assert_eq!(op, OP_GPU_COMPUTE_SUBMIT);
        assert_eq!(GpuComputeReq::decode_pdx(op, words), Ok(submit));
        let raw = submit.to_bytes().unwrap();
        assert_eq!(GpuComputeReq::from_bytes(&raw), Ok(submit));

        let dma = GpuComputeReq::dma_copy(
            0x0000_0010_0000_1000,
            0x0000_0020_0000_2000,
            65536,
            GPU_REQ_FLAG_SYS_DMA_SLAB,
        );
        let (op_dma, w_dma) = dma.encode_pdx().unwrap();
        assert_eq!(op_dma, OP_GPU_DMA_COPY);
        assert_eq!(GpuComputeReq::decode_pdx(op_dma, w_dma), Ok(dma));

        let flush = GpuComputeReq::flush_batch();
        let (op_f, w_f) = flush.encode_pdx().unwrap();
        assert_eq!(op_f, OP_GPU_FLUSH_BATCH);
        assert_eq!(GpuComputeReq::decode_pdx(op_f, w_f), Ok(flush));

        let poll = GpuComputeReq::poll_fence(0x0000_1234_5678_9abc);
        let (op_p, w_p) = poll.encode_pdx().unwrap();
        assert_eq!(op_p, OP_GPU_POLL_FENCE);
        assert_eq!(GpuComputeReq::decode_pdx(op_p, w_p), Ok(poll));

        let reply = GpuFenceReply::ok(0x1234_5678, true);
        assert_eq!(GpuFenceReply::from_pdx_word(reply.to_pdx_word()), reply);
        let r_bytes = reply.to_bytes();
        assert_eq!(GpuFenceReply::from_bytes(&r_bytes), Ok(reply));
        assert_eq!(GpuFenceReply::from_pdx_word(u64::MAX).status, GPU_REPLY_ERR_UNSUPPORTED);
    }

    #[test]
    fn req_validation_fails_closed() {
        // Misaligned QMD VA
        assert_eq!(
            GpuComputeReq::submit_compute(0x10_0004_0080, 1, 0, 0).encode_pdx(),
            Err(GpuComputeError::UnalignedAddress)
        );
        // PKU sealed without valid key (1..=15)
        assert_eq!(
            GpuComputeReq::submit_compute(0x10_0004_0000, 1, GPU_REQ_FLAG_PKU_SEALED, 0).encode_pdx(),
            Err(GpuComputeError::InvalidPkuKey)
        );
        // Zero-length or oversized DMA copy
        assert_eq!(
            GpuComputeReq::dma_copy(0x1000, 0x2000, 0, 0).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        assert_eq!(
            GpuComputeReq::dma_copy(0x1000, 0x2000, GPU_MAX_DMA_COPY_BYTES + 4, 0).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        // Unknown opcode / version / flags
        assert_eq!(
            GpuComputeReq::decode_pdx(0xdead_beef, [0; 3]),
            Err(GpuComputeError::UnsupportedOpcode)
        );
        assert_eq!(
            GpuComputeReq::decode_pdx(OP_GPU_FLUSH_BATCH, [0, 0, 0]),
            Err(GpuComputeError::InvalidVersion)
        );
    }

    #[test]
    fn slab_map_unmap_and_reply_roundtrip_pdx_and_bytes() {
        let map_req = GpuSlabMapReq::map(
            0x0000_0001_2345_0000,
            64 * 1024,
            GPU_SLAB_FLAG_READ | GPU_SLAB_FLAG_WRITE | GPU_SLAB_FLAG_VOLATILE | GPU_SLAB_FLAG_VA_40BIT,
        );
        let (op_m, words_m) = map_req.encode_pdx().unwrap();
        assert_eq!(op_m, OP_GPU_MAP_SLAB);
        assert_eq!(GpuSlabMapReq::decode_pdx(op_m, words_m), Ok(map_req));
        let bytes_m = map_req.to_bytes().unwrap();
        assert_eq!(GpuSlabMapReq::from_bytes(&bytes_m), Ok(map_req));

        let unmap_req = GpuSlabMapReq::unmap(42, 0x0001_2345);
        let (op_u, words_u) = unmap_req.encode_pdx().unwrap();
        assert_eq!(op_u, OP_GPU_UNMAP_SLAB);
        assert_eq!(GpuSlabMapReq::decode_pdx(op_u, words_u), Ok(unmap_req));
        let bytes_u = unmap_req.to_bytes().unwrap();
        assert_eq!(GpuSlabMapReq::from_bytes(&bytes_u), Ok(unmap_req));

        let mapped_rep = GpuSlabReply::mapped(42, 0x0001_2345, GPU_DYNAMIC_SLAB_VA_BASE + 0x0002_3000);
        assert!(mapped_rep.is_ok());
        assert_eq!(GpuSlabReply::from_pdx_word(mapped_rep.to_pdx_word()), mapped_rep);
        assert_eq!(GpuSlabReply::from_bytes(&mapped_rep.to_bytes()), Ok(mapped_rep));

        let unmapped_rep = GpuSlabReply::unmapped(42, 0x0001_2345);
        assert!(unmapped_rep.is_ok());
        assert_eq!(GpuSlabReply::from_pdx_word(unmapped_rep.to_pdx_word()), unmapped_rep);

        assert_eq!(GpuSlabReply::from_pdx_word(u64::MAX).status, GPU_REPLY_ERR_UNSUPPORTED);
        assert!(!GpuSlabReply::err(GPU_REPLY_OK).is_ok());
    }

    #[test]
    fn slab_map_validation_fails_closed() {
        // Unaligned bus address
        assert_eq!(
            GpuSlabMapReq::map(0x8000_0001, 4096, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::UnalignedAddress)
        );
        // Zero bus address or > 52-bit bus address or wrapping span
        assert_eq!(
            GpuSlabMapReq::map(0, 4096, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::GpuVaOutOfBounds)
        );
        assert_eq!(
            GpuSlabMapReq::map(1u64 << 52, 4096, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::GpuVaOutOfBounds)
        );
        assert_eq!(
            GpuSlabMapReq::map(GPU_BUS_ADDR_MAX_52BIT + 1 - 4096, 8192, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::GpuVaOutOfBounds)
        );
        // Zero, unaligned, or oversized length
        assert_eq!(
            GpuSlabMapReq::map(0x1000_0000, 0, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        assert_eq!(
            GpuSlabMapReq::map(0x1000_0000, 4097, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        assert_eq!(
            GpuSlabMapReq::map(0x1000_0000, GPU_MAX_SLAB_BYTES + 4096, GPU_SLAB_FLAG_READ).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        // Missing R/W permission or unknown flag bits
        assert_eq!(
            GpuSlabMapReq::map(0x1000_0000, 4096, GPU_SLAB_FLAG_VOLATILE).encode_pdx(),
            Err(GpuComputeError::InvalidRequest)
        );
        assert_eq!(
            GpuSlabMapReq::map(0x1000_0000, 4096, 0x80).encode_pdx(),
            Err(GpuComputeError::UnknownFlags)
        );
        // Unmap validation: zero generation, out-of-range slab_id, or non-zero flags/addr
        assert_eq!(
            GpuSlabMapReq::unmap(0, 0).encode_pdx(),
            Err(GpuComputeError::InvalidRequest)
        );
        assert_eq!(
            GpuSlabMapReq::unmap(GPU_SLAB_MAX_SLOTS, 1).encode_pdx(),
            Err(GpuComputeError::InvalidRequest)
        );
        let mut bad_unmap = GpuSlabMapReq::unmap(1, 1);
        bad_unmap.flags = GPU_SLAB_FLAG_READ;
        assert_eq!(bad_unmap.encode_pdx(), Err(GpuComputeError::UnknownFlags));
        let mut bad_res = GpuSlabMapReq::map(0x1000_0000, 4096, GPU_SLAB_FLAG_READ);
        bad_res._reserved0 = 1;
        assert_eq!(bad_res.encode_pdx(), Err(GpuComputeError::ReservedBitsNonZero));
    }

    #[test]
    fn ozaki_stage_roundtrip_and_validation() {
        let meta = GpuOzakiStageMeta::new(
            GPU_DYNAMIC_SLAB_VA_BASE + 0x1000,
            GPU_DYNAMIC_SLAB_VA_BASE + 0x1_0000,
            12,
            GPU_REQ_FLAG_SYS_DMA_SLAB | GPU_REQ_FLAG_FLUSH,
            0,
        );
        let (op, words) = meta.encode_pdx().unwrap();
        assert_eq!(op, OP_GPU_OZAKI_STAGE);
        assert_eq!(GpuOzakiStageMeta::decode_pdx(op, words), Ok(meta));
        let raw = meta.to_bytes().unwrap();
        assert_eq!(GpuOzakiStageMeta::from_bytes(&raw), Ok(meta));
        assert_eq!(GpuComputeReq::decode_pdx(op, words), Ok(meta.to_compute_req()));

        // Zero QMD VA, misaligned QMD VA, >40-bit QMD VA, and 0 slices must fail closed.
        assert_eq!(
            GpuOzakiStageMeta::new(0, 0, 4, GPU_REQ_FLAG_SYS_DMA_SLAB, 0).encode_pdx(),
            Err(GpuComputeError::GpuVaOutOfBounds)
        );
        assert_eq!(
            GpuOzakiStageMeta::new(GPU_DYNAMIC_SLAB_VA_BASE + 0x80, 0, 4, 0, 0).encode_pdx(),
            Err(GpuComputeError::UnalignedAddress)
        );
        assert_eq!(
            GpuOzakiStageMeta::new(1u64 << 40, 0, 4, 0, 0).encode_pdx(),
            Err(GpuComputeError::GpuVaOutOfBounds)
        );
        assert_eq!(
            GpuOzakiStageMeta::new(GPU_DYNAMIC_SLAB_VA_BASE, 0, 0, 0, 0).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
        assert_eq!(
            GpuOzakiStageMeta::new(GPU_DYNAMIC_SLAB_VA_BASE, 0, GPU_MAX_COMPUTE_CHAIN_LEN + 1, 0, 0).encode_pdx(),
            Err(GpuComputeError::InvalidLength)
        );
    }
}

