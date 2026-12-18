// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Typed GSP-RM 535.113.01 Ampere compute-channel RPC builders and helpers.
//!
//! Covers the RM allocation, page-directory binding, GR context promotion,
//! channel-group scheduling, work-submit token, and TLB invalidation RPCs
//! required to bring up an Ampere (`GA10x`) `0xC7C0` compute + `0xC7B5` GRCE
//! DMA channel on top of an externally-owned GMMU v2 VA space ([`crate::gmmu`]).
//!
//! All struct layouts and offsets are pinned against NVIDIA
//! `open-gpu-kernel-modules` `535.113.01` (MIT/GPL) and `alesha-pro/llm.asm`
//! (`00-engine/baremetal/drivers/nvidia_ga10x/ga10x_m2.inc`, MIT).

use crate::rm::{self, Session};
use crate::{rd32, wait_for, wr16, wr32, wr64, Clock, Error, Mmio};

// ── RPC function numbers ────────────────────────────────────────────────────

/// `NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY` (`rpc_set_page_directory_v1E_05`).
pub const FN_SET_PAGE_DIRECTORY: u32 = 54;

// ── RM hardware / object class IDs ──────────────────────────────────────────

pub const CLASS_FERMI_VASPACE_A: u32 = 0x0000_90f1;
pub const CLASS_KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_a06c;
pub const CLASS_FERMI_CONTEXT_SHARE_A: u32 = 0x0000_9067;
pub const CLASS_AMPERE_CHANNEL_GPFIFO_A: u32 = 0x0000_c56f;
pub const CLASS_AMPERE_COMPUTE_B: u32 = 0x0000_c7c0;
pub const CLASS_AMPERE_3D_B: u32 = 0x0000_c797;
pub const CLASS_AMPERE_DMA_COPY_A: u32 = 0x0000_c7b5;

// ── RM control command opcodes ──────────────────────────────────────────────

/// `NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE`.
pub const CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2a08;
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO`.
pub const CTRL_GR_CTX_BUF_INFO: u32 = 0x2080_0a32;
/// `NV2080_CTRL_CMD_GPU_PROMOTE_CTX`.
pub const CTRL_GPU_PROMOTE_CTX: u32 = 0x2080_012b;
/// `NV2080_CTRL_CMD_DMA_INVALIDATE_TLB`.
pub const CTRL_DMA_INVALIDATE_TLB: u32 = 0x2080_2502;
/// `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE`.
pub const CTRL_GPFIFO_SCHEDULE: u32 = 0xa06c_0101;
/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN`.
pub const CTRL_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;

// ── Engine, VA-space, PD, memory-descriptor, and channel flags ──────────────

/// `NV2080_ENGINE_TYPE_GRAPHICS` (GR0).
pub const ENGINE_TYPE_GRAPHICS: u32 = 1;

/// `NV_VASPACE_ALLOCATION_INDEX_GPU_NEW`.
pub const VASPACE_INDEX_GPU_NEW: u32 = 0;
/// `NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED` (`BIT(3)`).
pub const VASPACE_FLAGS_IS_EXTERNALLY_OWNED: u32 = 1 << 3;
/// `NV_VASPACE_BIG_PAGE_SIZE_64K`.
pub const VASPACE_BIG_PAGE_SIZE_64K: u32 = 64 * 1024;
/// 49-bit Ampere GPU VA space size (`1 << 49`).
pub const AMPERE_VA_SPACE_SIZE: u64 = 1u64 << 49;

/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_VIDMEM`.
pub const SET_PD_FLAG_APERTURE_VIDMEM: u32 = 0;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_SYSMEM_COH`.
pub const SET_PD_FLAG_APERTURE_SYSMEM_COH: u32 = 1;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_SYSMEM_NONCOH`.
pub const SET_PD_FLAG_APERTURE_SYSMEM_NONCOH: u32 = 2;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS_TRUE` (`BIT(3)`).
pub const SET_PD_FLAG_ALL_CHANNELS: u32 = 1 << 3;
/// Coherent sysmem PD3 root applied to all channels in the VA space (`0x09`).
pub const SET_PD_FLAGS_SYSMEM_COH_ALL_CHANNELS: u32 =
    SET_PD_FLAG_APERTURE_SYSMEM_COH | SET_PD_FLAG_ALL_CHANNELS;
/// 49-bit Ampere GMMU v2 root PD3 has 4 entries.
pub const AMPERE_PD3_ENTRIES: u32 = 4;

/// `NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_SYNC`.
pub const CTXSHARE_FLAGS_SUBCONTEXT_SYNC: u32 = 0;

/// `NV_MEMORY_DESC_PARAMS.addressSpace`: local video memory (FB).
pub const ADDR_SPACE_VIDMEM: u32 = 0;
/// `NV_MEMORY_DESC_PARAMS.addressSpace`: system memory (PCIe host RAM).
pub const ADDR_SPACE_SYSMEM: u32 = 1;
/// `NV_MEMORY_DESC_PARAMS.cacheAttrib`: CPU cached / coherent.
pub const CACHE_ATTRIB_CACHED: u32 = 0;

/// `NV_CHANNEL_ALLOC_PARAMS.internalFlags`:
/// `PRIVILEGE_ADMIN (1<<0) | ERROR_NOTIFIER_NONE (1<<2) | ECC_NONE (1<<4)`.
pub const CHAN_INTERNAL_FLAGS_DEFAULT: u32 = 0x15;
/// `NV_MAX_SUBDEVICES` in 535.113.01.
pub const NV_MAX_SUBDEVICES: usize = 8;

/// `NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES`.
pub const PROMOTE_CTX_MAX_ENTRIES: usize = 16;
/// `physAttr` for coherent sysmem, GPU non-cacheable (`COH_SYS (1) | GPU_CACHEABLE_NO (4)`).
pub const PROMOTE_PHYS_ATTR_SYSMEM_COH_NONCACHEABLE: u32 = 5;

/// `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_*`.
pub const PROMOTE_BUF_ID_MAIN: u16 = 0;
pub const PROMOTE_BUF_ID_PM: u16 = 1;
pub const PROMOTE_BUF_ID_PATCH: u16 = 2;
pub const PROMOTE_BUF_ID_BUFFER_BUNDLE_CB: u16 = 3;
pub const PROMOTE_BUF_ID_PAGEPOOL: u16 = 4;
pub const PROMOTE_BUF_ID_ATTRIBUTE_CB: u16 = 5;
pub const PROMOTE_BUF_ID_RTV_CB_GLOBAL: u16 = 6;
pub const PROMOTE_BUF_ID_GFXP_POOL: u16 = 7;
pub const PROMOTE_BUF_ID_GFXP_CTRL_BLK: u16 = 8;
pub const PROMOTE_BUF_ID_FECS_EVENT: u16 = 9;
pub const PROMOTE_BUF_ID_PRIV_ACCESS_MAP: u16 = 10;
pub const PROMOTE_BUF_ID_UNRESTRICTED_PRIV_ACCESS_MAP: u16 = 11;
pub const PROMOTE_BUF_ID_GLOBAL_PRIV_ACCESS_MAP: u16 = 12;

/// `NV2080_CTRL_INTERNAL_GR_MAX_ENGINES` in 535.113.01.
pub const GR_CTX_BUF_INFO_ENGINES: usize = 8;
/// `NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_COUNT` in 535.113.01.
pub const GR_CTX_BUF_INFO_IDS: usize = 0x19;
/// Byte size of `NV2080_CTRL_INTERNAL_STATIC_GR_GET_CONTEXT_BUFFERS_INFO_PARAMS`.
pub const GR_CTX_BUF_INFO_SIZE: usize = GR_CTX_BUF_INFO_ENGINES * GR_CTX_BUF_INFO_IDS * 8;

/// Direct GA10x BAR0 MMU TLB invalidation registers (`NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_*`).
/// Required for `IS_EXTERNALLY_OWNED` VA spaces where RM's `DMA_INVALIDATE_TLB` may be a no-op.
pub const BAR0_MMU_INVALIDATE_PDB: u32 = 0x00b8_30a0;
pub const BAR0_MMU_INVALIDATE_UPPER_PDB: u32 = 0x00b8_30a4;
pub const BAR0_MMU_INVALIDATE: u32 = 0x00b8_30b0;
/// `TRIGGER (1<<31) | ACK_GLOBALLY (1<<7) | SYS_MEMBAR (1<<6) | ALL_PDB (1<<1) | ALL_VA (1<<0)`.
pub const MMU_INVALIDATE_TRIGGER_ALL: u32 = 0x8000_00c3;
/// `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB_APERTURE_SYS_MEM` (bit 1).
pub const MMU_INVALIDATE_PDB_APERTURE_SYSMEM: u32 = 2;

/// `NV2080_CTRL_DMA_INVALIDATE_TLB_ENGINE_GRAPHICS_TRUE`.
pub const INVALIDATE_TLB_ENGINE_GRAPHICS: u32 = 1;

// ── Struct byte sizes (535.113.01) ──────────────────────────────────────────

pub const VASPACE_ALLOC_SIZE: usize = 48;
pub const SET_PAGE_DIRECTORY_SIZE: usize = 48;
pub const CHANNEL_GROUP_ALLOC_SIZE: usize = 20;
pub const CONTEXT_SHARE_ALLOC_SIZE: usize = 12;
pub const MEMORY_DESC_SIZE: usize = 24;
pub const GPFIFO_ALLOC_SIZE: usize = 360;
pub const PROMOTE_CTX_ENTRY_SIZE: usize = 32;
pub const PROMOTE_CTX_PARAMS_SIZE: usize = 560;
pub const GPFIFO_SCHEDULE_SIZE: usize = 2;
pub const WORK_SUBMIT_TOKEN_SIZE: usize = 4;
pub const INVALIDATE_TLB_SIZE: usize = 16;

// ── Parameter structs (535.113.01) ──────────────────────────────────────────

/// `NV_VASPACE_ALLOCATION_PARAMETERS` (48 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct VaSpaceAllocParams {
    pub index: u32,
    pub flags: u32,
    pub va_size: u64,
    pub va_start_internal: u64,
    pub va_limit_internal: u64,
    pub big_page_size: u32,
    pub _pad: u32,
    pub va_base: u64,
}

impl VaSpaceAllocParams {
    /// Externally-owned 49-bit Ampere GMMU v2 VA space (`0x90F1`, flags `0x08`).
    pub const fn externally_owned_49bit() -> Self {
        Self {
            index: VASPACE_INDEX_GPU_NEW,
            flags: VASPACE_FLAGS_IS_EXTERNALLY_OWNED,
            va_size: AMPERE_VA_SPACE_SIZE,
            va_start_internal: 0,
            va_limit_internal: 0,
            big_page_size: VASPACE_BIG_PAGE_SIZE_64K,
            _pad: 0,
            va_base: 0,
        }
    }

    pub fn to_bytes(&self) -> [u8; VASPACE_ALLOC_SIZE] {
        let mut out = [0u8; VASPACE_ALLOC_SIZE];
        wr32(&mut out, 0, self.index);
        wr32(&mut out, 4, self.flags);
        wr64(&mut out, 8, self.va_size);
        wr64(&mut out, 16, self.va_start_internal);
        wr64(&mut out, 24, self.va_limit_internal);
        wr32(&mut out, 32, self.big_page_size);
        wr64(&mut out, 40, self.va_base);
        out
    }
}

/// `rpc_set_page_directory_v1E_05` (48 bytes, RPC fn 54).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SetPageDirectoryParams {
    pub h_client: u32,
    pub h_device: u32,
    pub pasid: u32,
    pub _pad: u32,
    pub phys_address: u64,
    pub num_entries: u32,
    pub flags: u32,
    pub h_vaspace: u32,
    pub ch_id: u32,
    pub sub_device_id: u32,
    pub params_pasid: u32,
}

impl SetPageDirectoryParams {
    /// Bind an externally-owned 49-bit Ampere PD3 root in coherent sysmem to `h_vaspace`.
    pub const fn ampere_sysmem_coh(
        h_client: u32,
        h_device: u32,
        h_vaspace: u32,
        pd3_bus_addr: u64,
    ) -> Self {
        Self {
            h_client,
            h_device,
            pasid: 0,
            _pad: 0,
            phys_address: pd3_bus_addr,
            num_entries: AMPERE_PD3_ENTRIES,
            flags: SET_PD_FLAGS_SYSMEM_COH_ALL_CHANNELS,
            h_vaspace,
            ch_id: 0,
            sub_device_id: 0,
            params_pasid: 0,
        }
    }

    pub fn to_bytes(&self) -> [u8; SET_PAGE_DIRECTORY_SIZE] {
        let mut out = [0u8; SET_PAGE_DIRECTORY_SIZE];
        wr32(&mut out, 0, self.h_client);
        wr32(&mut out, 4, self.h_device);
        wr32(&mut out, 8, self.pasid);
        wr64(&mut out, 16, self.phys_address);
        wr32(&mut out, 24, self.num_entries);
        wr32(&mut out, 28, self.flags);
        wr32(&mut out, 32, self.h_vaspace);
        wr32(&mut out, 36, self.ch_id);
        wr32(&mut out, 40, self.sub_device_id);
        wr32(&mut out, 44, self.params_pasid);
        out
    }
}

/// `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (20 bytes, class `0xA06C`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ChannelGroupAllocParams {
    pub h_object_error: u32,
    pub h_object_ecc_error: u32,
    pub h_vaspace: u32,
    pub engine_type: u32,
    pub b_is_calling_context_vgpu_plugin: u8,
    pub _pad: [u8; 3],
}

impl ChannelGroupAllocParams {
    pub const fn graphics() -> Self {
        Self {
            h_object_error: 0,
            h_object_ecc_error: 0,
            h_vaspace: 0,
            engine_type: ENGINE_TYPE_GRAPHICS,
            b_is_calling_context_vgpu_plugin: 0,
            _pad: [0; 3],
        }
    }

    pub fn to_bytes(&self) -> [u8; CHANNEL_GROUP_ALLOC_SIZE] {
        let mut out = [0u8; CHANNEL_GROUP_ALLOC_SIZE];
        wr32(&mut out, 0, self.h_object_error);
        wr32(&mut out, 4, self.h_object_ecc_error);
        wr32(&mut out, 8, self.h_vaspace);
        wr32(&mut out, 12, self.engine_type);
        out[16] = self.b_is_calling_context_vgpu_plugin;
        out
    }
}

/// `NV_CTXSHARE_ALLOCATION_PARAMETERS` (12 bytes, class `0x9067`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ContextShareAllocParams {
    pub h_vaspace: u32,
    pub flags: u32,
    pub subctx_id: u32,
}

impl ContextShareAllocParams {
    /// Synchronous subcontext 0 bound to `h_vaspace` (required for first-boot GR golden ctx).
    pub const fn sync(h_vaspace: u32) -> Self {
        Self { h_vaspace, flags: CTXSHARE_FLAGS_SUBCONTEXT_SYNC, subctx_id: 0 }
    }

    pub fn to_bytes(&self) -> [u8; CONTEXT_SHARE_ALLOC_SIZE] {
        let mut out = [0u8; CONTEXT_SHARE_ALLOC_SIZE];
        wr32(&mut out, 0, self.h_vaspace);
        wr32(&mut out, 4, self.flags);
        wr32(&mut out, 8, self.subctx_id);
        out
    }
}

/// `NV_MEMORY_DESC_PARAMS` (24 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MemoryDescParams {
    pub base: u64,
    pub size: u64,
    pub address_space: u32,
    pub cache_attrib: u32,
}

impl MemoryDescParams {
    pub const fn sysmem_cached(base: u64, size: u64) -> Self {
        Self { base, size, address_space: ADDR_SPACE_SYSMEM, cache_attrib: CACHE_ATTRIB_CACHED }
    }

    fn write_to(&self, out: &mut [u8], off: usize) {
        wr64(out, off, self.base);
        wr64(out, off + 8, self.size);
        wr32(out, off + 16, self.address_space);
        wr32(out, off + 20, self.cache_attrib);
    }
}

/// `NV_CHANNEL_ALLOC_PARAMS` / `NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS` (360 bytes in 535.113.01, class `0xC56F`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GpFifoAllocParams {
    pub h_object_error: u32,
    pub h_object_buffer: u32,
    pub gp_fifo_offset: u64,
    pub gp_fifo_entries: u32,
    pub flags: u32,
    pub h_context_share: u32,
    pub h_vaspace: u32,
    pub h_userd_memory: [u32; NV_MAX_SUBDEVICES],
    pub userd_offset: [u64; NV_MAX_SUBDEVICES],
    pub engine_type: u32,
    pub cid: u32,
    pub sub_device_id: u32,
    pub h_object_ecc_error: u32,
    pub instance_mem: MemoryDescParams,
    pub userd_mem: MemoryDescParams,
    pub ramfc_mem: MemoryDescParams,
    pub mthdbuf_mem: MemoryDescParams,
    pub h_phys_channel_group: u32,
    pub internal_flags: u32,
    pub error_notifier_mem: MemoryDescParams,
    pub ecc_error_notifier_mem: MemoryDescParams,
    pub process_id: u32,
    pub sub_process_id: u32,
    pub encrypt_iv: [u32; 3],
    pub decrypt_iv: [u32; 3],
    pub hmac_nonce: [u32; 8],
}

impl Default for GpFifoAllocParams {
    fn default() -> Self {
        Self {
            h_object_error: 0,
            h_object_buffer: 0,
            gp_fifo_offset: 0,
            gp_fifo_entries: 0,
            flags: 0,
            h_context_share: 0,
            h_vaspace: 0,
            h_userd_memory: [0; NV_MAX_SUBDEVICES],
            userd_offset: [0; NV_MAX_SUBDEVICES],
            engine_type: 0,
            cid: 0,
            sub_device_id: 0,
            h_object_ecc_error: 0,
            instance_mem: MemoryDescParams::default(),
            userd_mem: MemoryDescParams::default(),
            ramfc_mem: MemoryDescParams::default(),
            mthdbuf_mem: MemoryDescParams::default(),
            h_phys_channel_group: 0,
            internal_flags: 0,
            error_notifier_mem: MemoryDescParams::default(),
            ecc_error_notifier_mem: MemoryDescParams::default(),
            process_id: 0,
            sub_process_id: 0,
            encrypt_iv: [0; 3],
            decrypt_iv: [0; 3],
            hmac_nonce: [0; 8],
        }
    }
}

impl GpFifoAllocParams {
    /// Build parameters for an Ampere GR/compute+GRCE GPFIFO channel inside a TSG.
    ///
    /// Note: `h_vaspace` is intentionally left `0` because the channel belongs to a
    /// channel group and inherits its VA space through `h_context_share`.
    pub fn ampere_compute(
        h_context_share: u32,
        gp_fifo_va: u64,
        gp_fifo_entries: u32,
        inst_bus: u64,
        userd_bus: u64,
        mthdbuf_bus: u64,
        mthdbuf_size: u64,
    ) -> Self {
        Self {
            gp_fifo_offset: gp_fifo_va,
            gp_fifo_entries,
            h_context_share,
            engine_type: ENGINE_TYPE_GRAPHICS,
            instance_mem: MemoryDescParams::sysmem_cached(inst_bus, 4096),
            userd_mem: MemoryDescParams::sysmem_cached(userd_bus, 512),
            ramfc_mem: MemoryDescParams::sysmem_cached(inst_bus, 512),
            mthdbuf_mem: MemoryDescParams::sysmem_cached(mthdbuf_bus, mthdbuf_size),
            internal_flags: CHAN_INTERNAL_FLAGS_DEFAULT,
            ..Self::default()
        }
    }

    pub fn to_bytes(&self) -> [u8; GPFIFO_ALLOC_SIZE] {
        let mut out = [0u8; GPFIFO_ALLOC_SIZE];
        wr32(&mut out, 0, self.h_object_error);
        wr32(&mut out, 4, self.h_object_buffer);
        wr64(&mut out, 8, self.gp_fifo_offset);
        wr32(&mut out, 16, self.gp_fifo_entries);
        wr32(&mut out, 20, self.flags);
        wr32(&mut out, 24, self.h_context_share);
        wr32(&mut out, 28, self.h_vaspace);
        for i in 0..NV_MAX_SUBDEVICES {
            wr32(&mut out, 32 + i * 4, self.h_userd_memory[i]);
            wr64(&mut out, 64 + i * 8, self.userd_offset[i]);
        }
        wr32(&mut out, 128, self.engine_type);
        wr32(&mut out, 132, self.cid);
        wr32(&mut out, 136, self.sub_device_id);
        wr32(&mut out, 140, self.h_object_ecc_error);
        self.instance_mem.write_to(&mut out, 144);
        self.userd_mem.write_to(&mut out, 168);
        self.ramfc_mem.write_to(&mut out, 192);
        self.mthdbuf_mem.write_to(&mut out, 216);
        wr32(&mut out, 240, self.h_phys_channel_group);
        wr32(&mut out, 244, self.internal_flags);
        self.error_notifier_mem.write_to(&mut out, 248);
        self.ecc_error_notifier_mem.write_to(&mut out, 272);
        wr32(&mut out, 296, self.process_id);
        wr32(&mut out, 300, self.sub_process_id);
        for i in 0..3 {
            wr32(&mut out, 304 + i * 4, self.encrypt_iv[i]);
            wr32(&mut out, 316 + i * 4, self.decrypt_iv[i]);
        }
        for i in 0..8 {
            wr32(&mut out, 328 + i * 4, self.hmac_nonce[i]);
        }
        out
    }
}

/// `NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY` (32 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PromoteCtxEntry {
    pub gpu_phys_addr: u64,
    pub gpu_virt_addr: u64,
    pub size: u64,
    pub phys_attr: u32,
    pub buffer_id: u16,
    pub b_initialize: u8,
    pub b_nonmapped: u8,
}

impl PromoteCtxEntry {
    /// Entry backed by zeroed coherent sysmem that GSP-RM must initialize before promotion.
    pub const fn initialized(buffer_id: u16, gpu_phys_addr: u64, gpu_virt_addr: u64, size: u64) -> Self {
        Self {
            gpu_phys_addr,
            gpu_virt_addr,
            size,
            phys_attr: PROMOTE_PHYS_ATTR_SYSMEM_COH_NONCACHEABLE,
            buffer_id,
            b_initialize: 1,
            b_nonmapped: 0,
        }
    }

    /// Global CB / pool entry that only binds `gpu_virt_addr` (`b_initialize = 0`).
    pub const fn va_only(buffer_id: u16, gpu_virt_addr: u64) -> Self {
        Self {
            gpu_phys_addr: 0,
            gpu_virt_addr,
            size: 0,
            phys_attr: 0,
            buffer_id,
            b_initialize: 0,
            b_nonmapped: 0,
        }
    }

    fn write_to(&self, out: &mut [u8], off: usize) {
        wr64(out, off, self.gpu_phys_addr);
        wr64(out, off + 8, self.gpu_virt_addr);
        wr64(out, off + 16, self.size);
        wr32(out, off + 24, self.phys_attr);
        wr16(out, off + 28, self.buffer_id);
        out[off + 30] = self.b_initialize;
        out[off + 31] = self.b_nonmapped;
    }
}

/// `NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS` (560 bytes, control `0x2080012B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PromoteCtxParams {
    pub engine_type: u32,
    pub h_client: u32,
    pub ch_id: u32,
    pub h_chan_client: u32,
    pub h_object: u32,
    pub h_virt_memory: u32,
    pub virt_address: u64,
    pub size: u64,
    pub entry_count: u32,
    pub _pad: u32,
    pub promote_entry: [PromoteCtxEntry; PROMOTE_CTX_MAX_ENTRIES],
}

impl Default for PromoteCtxParams {
    fn default() -> Self {
        Self {
            engine_type: 0,
            h_client: 0,
            ch_id: 0,
            h_chan_client: 0,
            h_object: 0,
            h_virt_memory: 0,
            virt_address: 0,
            size: 0,
            entry_count: 0,
            _pad: 0,
            promote_entry: [PromoteCtxEntry::default(); PROMOTE_CTX_MAX_ENTRIES],
        }
    }
}

impl PromoteCtxParams {
    pub fn new_graphics(h_chan_client: u32, h_object: u32) -> Self {
        Self {
            engine_type: ENGINE_TYPE_GRAPHICS,
            h_chan_client,
            h_object,
            ..Self::default()
        }
    }

    pub fn push(&mut self, entry: PromoteCtxEntry) -> Result<(), Error> {
        let idx = self.entry_count as usize;
        if idx >= PROMOTE_CTX_MAX_ENTRIES {
            return Err(Error::BufferTooSmall {
                need: idx + 1,
                have: PROMOTE_CTX_MAX_ENTRIES,
            });
        }
        self.promote_entry[idx] = entry;
        self.entry_count += 1;
        Ok(())
    }

    pub fn to_bytes(&self) -> [u8; PROMOTE_CTX_PARAMS_SIZE] {
        let mut out = [0u8; PROMOTE_CTX_PARAMS_SIZE];
        wr32(&mut out, 0, self.engine_type);
        wr32(&mut out, 4, self.h_client);
        wr32(&mut out, 8, self.ch_id);
        wr32(&mut out, 12, self.h_chan_client);
        wr32(&mut out, 16, self.h_object);
        wr32(&mut out, 20, self.h_virt_memory);
        wr64(&mut out, 24, self.virt_address);
        wr64(&mut out, 32, self.size);
        wr32(&mut out, 40, self.entry_count);
        for i in 0..PROMOTE_CTX_MAX_ENTRIES {
            self.promote_entry[i].write_to(&mut out, 48 + i * PROMOTE_CTX_ENTRY_SIZE);
        }
        out
    }
}

/// `NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS` (2 bytes in 535.113.01, control `0xA06C0101`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct GpFifoScheduleParams {
    pub b_enable: u8,
    pub b_skip_submit: u8,
}

impl GpFifoScheduleParams {
    pub const fn enable() -> Self {
        Self { b_enable: 1, b_skip_submit: 0 }
    }

    pub const fn to_bytes(&self) -> [u8; GPFIFO_SCHEDULE_SIZE] {
        [self.b_enable, self.b_skip_submit]
    }
}

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS` (4 bytes, control `0xC36F0108`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct WorkSubmitTokenParams {
    pub work_submit_token: u32,
}

impl WorkSubmitTokenParams {
    pub const fn sentinel() -> Self {
        Self { work_submit_token: u32::MAX }
    }

    pub fn to_bytes(&self) -> [u8; WORK_SUBMIT_TOKEN_SIZE] {
        self.work_submit_token.to_le_bytes()
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        let tok = rd32(b, 0).ok_or(Error::Gsp("GET_WORK_SUBMIT_TOKEN reply too short"))?;
        Ok(Self { work_submit_token: tok })
    }
}

/// `NV2080_CTRL_DMA_INVALIDATE_TLB_PARAMS` (16 bytes, control `0x20802502`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct InvalidateTlbParams {
    pub h_client: u32,
    pub h_device: u32,
    pub engine: u32,
    pub h_vaspace: u32,
}

impl InvalidateTlbParams {
    pub const fn new(h_client: u32, h_device: u32, h_vaspace: u32) -> Self {
        Self {
            h_client,
            h_device,
            engine: INVALIDATE_TLB_ENGINE_GRAPHICS,
            h_vaspace,
        }
    }

    pub fn to_bytes(&self) -> [u8; INVALIDATE_TLB_SIZE] {
        let mut out = [0u8; INVALIDATE_TLB_SIZE];
        wr32(&mut out, 0, self.h_client);
        wr32(&mut out, 4, self.h_device);
        wr32(&mut out, 8, self.engine);
        wr32(&mut out, 12, self.h_vaspace);
        out
    }
}

/// Parsed GR0 context buffer sizes & alignments from `CTRL_GR_CTX_BUF_INFO` (`0x20800A32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrCtxBufSizes {
    /// `(size, alignment)` per engine context buffer index (`0..0x19`).
    pub entries: [(u32, u32); GR_CTX_BUF_INFO_IDS],
}

impl GrCtxBufSizes {
    pub fn parse(b: &[u8]) -> Result<Self, Error> {
        if b.len() < GR_CTX_BUF_INFO_IDS * 8 {
            return Err(Error::Gsp("GR_CTX_BUF_INFO reply too short"));
        }
        let mut entries = [(0u32, 0u32); GR_CTX_BUF_INFO_IDS];
        for (i, slot) in entries.iter_mut().enumerate() {
            let sz = rd32(b, i * 8).unwrap_or(0);
            let align = rd32(b, i * 8 + 4).unwrap_or(0);
            *slot = (sz, align);
        }
        Ok(Self { entries })
    }

    pub fn size(&self, eng_idx: usize) -> u32 {
        self.entries.get(eng_idx).map(|&(s, _)| s).unwrap_or(0)
    }

    pub fn alignment(&self, eng_idx: usize) -> u32 {
        self.entries.get(eng_idx).map(|&(_, a)| a).unwrap_or(0)
    }
}

/// Descriptor for one GR context buffer to map and promote during bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrCtxBufSpec {
    pub buffer_id: u16,
    pub eng_idx: usize,
    pub initialize: bool,
    pub extra_headroom: u64,
}

/// Canonical Ampere GR context promotion order (secondary/global buffers first,
/// `MAIN` with `+2 MiB` mapped headroom last so FECS golden context init sees
/// valid secondary pointers).
pub const GR_CTX_PROMOTE_ORDER: &[GrCtxBufSpec] = &[
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_PATCH, eng_idx: 0x10, initialize: true, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_BUFFER_BUNDLE_CB, eng_idx: 0x11, initialize: false, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_PAGEPOOL, eng_idx: 0x12, initialize: false, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_ATTRIBUTE_CB, eng_idx: 0x13, initialize: false, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_RTV_CB_GLOBAL, eng_idx: 0x14, initialize: false, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_GFXP_POOL, eng_idx: 0x15, initialize: false, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_GFXP_CTRL_BLK, eng_idx: 0x16, initialize: true, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_FECS_EVENT, eng_idx: 0x17, initialize: true, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_PRIV_ACCESS_MAP, eng_idx: 0x18, initialize: true, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_UNRESTRICTED_PRIV_ACCESS_MAP, eng_idx: 0x18, initialize: true, extra_headroom: 0x1_0000 },
    GrCtxBufSpec { buffer_id: PROMOTE_BUF_ID_MAIN, eng_idx: 0x00, initialize: true, extra_headroom: 0x20_0000 },
];

// ── High-level handle set & Session helpers ─────────────────────────────────

/// RM object handles for one Ampere compute + GRCE DMA channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeChannelHandles {
    pub client: u32,
    pub device: u32,
    pub subdevice: u32,
    pub vaspace: u32,
    pub chgrp: u32,
    pub ctxshare: u32,
    pub channel: u32,
    pub compute_obj: u32,
    pub gr3d_obj: u32,
    pub copy_obj: u32,
}

impl ComputeChannelHandles {
    /// Default handle set hanging off [`rm::CLIENT`] / [`rm::DEVICE`] / [`rm::SUBDEVICE`].
    pub const fn default_for_rm_device() -> Self {
        Self {
            client: rm::CLIENT,
            device: rm::DEVICE,
            subdevice: rm::SUBDEVICE,
            vaspace: 0xc500_0001,
            chgrp: 0xc500_0002,
            ctxshare: 0xc500_0003,
            channel: 0xc500_0004,
            compute_obj: 0xc500_0005,
            gr3d_obj: 0xc500_0006,
            copy_obj: 0xc500_0007,
        }
    }
}

/// Direct GA10x BAR0 MMU TLB invalidation for a coherent-sysmem PD3 root.
pub fn bar0_invalidate_tlb(
    m: &mut impl Mmio,
    c: &mut impl Clock,
    pd3_bus_addr: u64,
) -> Result<(), Error> {
    let pdb_lo = (((pd3_bus_addr >> 12) as u32) << 4) | MMU_INVALIDATE_PDB_APERTURE_SYSMEM;
    let pdb_hi = ((pd3_bus_addr >> 40) as u32) & 0x000f_ffff;
    m.write(BAR0_MMU_INVALIDATE_PDB, pdb_lo);
    m.write(BAR0_MMU_INVALIDATE_UPPER_PDB, pdb_hi);
    m.write(BAR0_MMU_INVALIDATE, MMU_INVALIDATE_TRIGGER_ALL);
    wait_for(m, c, BAR0_MMU_INVALIDATE, 1 << 31, 0, 100_000, 1).map(|_| ())
}

impl<'m, 'a> Session<'m, 'a> {
    /// Allocate `FERMI_VASPACE_A` (`0x90F1`) under `device`.
    pub fn alloc_vaspace(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        device: u32,
        vaspace: u32,
        params: &VaSpaceAllocParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.alloc(m, c, client, device, vaspace, CLASS_FERMI_VASPACE_A, &bytes)
    }

    /// Bind an externally-owned GMMU v2 PD3 root via `RPC_SET_PAGE_DIRECTORY` (fn 54).
    pub fn set_page_directory(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        params: &SetPageDirectoryParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.call(m, c, FN_SET_PAGE_DIRECTORY, &bytes).map(|_| ())
    }

    /// Allocate `KEPLER_CHANNEL_GROUP_A` (`0xA06C`) under `device`.
    pub fn alloc_channel_group(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        device: u32,
        chgrp: u32,
        params: &ChannelGroupAllocParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.alloc(m, c, client, device, chgrp, CLASS_KEPLER_CHANNEL_GROUP_A, &bytes)
    }

    /// Allocate `FERMI_CONTEXT_SHARE_A` (`0x9067`) under `chgrp`.
    pub fn alloc_context_share(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        chgrp: u32,
        ctxshare: u32,
        params: &ContextShareAllocParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.alloc(m, c, client, chgrp, ctxshare, CLASS_FERMI_CONTEXT_SHARE_A, &bytes)
    }

    /// Allocate `AMPERE_CHANNEL_GPFIFO_A` (`0xC56F`) under `chgrp`.
    pub fn alloc_gpfifo_channel(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        chgrp: u32,
        channel: u32,
        params: &GpFifoAllocParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.alloc(m, c, client, chgrp, channel, CLASS_AMPERE_CHANNEL_GPFIFO_A, &bytes)
    }

    /// Attach a parameterless engine object (`0xC7C0`, `0xC797`, `0xC7B5`) to `channel`.
    pub fn alloc_engine_obj(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        channel: u32,
        object: u32,
        class: u32,
    ) -> Result<(), Error> {
        self.alloc(m, c, client, channel, object, class, &[])
    }

    /// Query CE fault method buffer size (`0x20802A08`) on GSP-RM's internal subdevice.
    pub fn query_ce_method_buf_size(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        internal_client: u32,
        internal_subdevice: u32,
    ) -> Result<u32, Error> {
        let r = self.control(
            m,
            c,
            internal_client,
            internal_subdevice,
            CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            &[0u8; 4],
        )?;
        rd32(r, 0).ok_or(Error::Gsp("CE_GET_FAULT_METHOD_BUFFER_SIZE reply too short"))
    }

    /// Query GR context buffer sizes (`0x20800A32`) on GSP-RM's internal subdevice.
    pub fn query_gr_ctx_buf_info(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        internal_client: u32,
        internal_subdevice: u32,
    ) -> Result<GrCtxBufSizes, Error> {
        let req = [0u8; GR_CTX_BUF_INFO_SIZE];
        let r = self.control(
            m,
            c,
            internal_client,
            internal_subdevice,
            CTRL_GR_CTX_BUF_INFO,
            &req,
        )?;
        GrCtxBufSizes::parse(r)
    }

    /// Promote GR context buffers (`0x2080012B`) on `subdevice`.
    pub fn promote_ctx(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        subdevice: u32,
        params: &PromoteCtxParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.control(m, c, client, subdevice, CTRL_GPU_PROMOTE_CTX, &bytes).map(|_| ())
    }

    /// Schedule a channel group (`0xA06C0101`) on `chgrp`.
    pub fn schedule_channel_group(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        chgrp: u32,
        params: &GpFifoScheduleParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.control(m, c, client, chgrp, CTRL_GPFIFO_SCHEDULE, &bytes).map(|_| ())
    }

    /// Fetch the BAR0 doorbell work-submit token (`0xC36F0108`) for `channel`.
    pub fn get_work_submit_token(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        channel: u32,
    ) -> Result<u32, Error> {
        let req = WorkSubmitTokenParams::sentinel().to_bytes();
        let r = self.control(m, c, client, channel, CTRL_GET_WORK_SUBMIT_TOKEN, &req)?;
        Ok(WorkSubmitTokenParams::from_bytes(r)?.work_submit_token)
    }

    /// Request RM-side TLB invalidation (`0x20802502`) on `subdevice`.
    pub fn invalidate_tlb(
        &mut self,
        m: &mut impl Mmio,
        c: &mut impl Clock,
        client: u32,
        subdevice: u32,
        params: &InvalidateTlbParams,
    ) -> Result<(), Error> {
        let bytes = params.to_bytes();
        self.control(m, c, client, subdevice, CTRL_DMA_INVALIDATE_TLB, &bytes).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};
    use crate::{rd16, rd32, rd64};

    #[test]
    fn class_ids_and_control_opcodes_match_535() {
        assert_eq!(FN_SET_PAGE_DIRECTORY, 54);
        assert_eq!(CLASS_FERMI_VASPACE_A, 0x90f1);
        assert_eq!(CLASS_KEPLER_CHANNEL_GROUP_A, 0xa06c);
        assert_eq!(CLASS_FERMI_CONTEXT_SHARE_A, 0x9067);
        assert_eq!(CLASS_AMPERE_CHANNEL_GPFIFO_A, 0xc56f);
        assert_eq!(CLASS_AMPERE_COMPUTE_B, 0xc7c0);
        assert_eq!(CLASS_AMPERE_3D_B, 0xc797);
        assert_eq!(CLASS_AMPERE_DMA_COPY_A, 0xc7b5);

        assert_eq!(CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE, 0x2080_2a08);
        assert_eq!(CTRL_GR_CTX_BUF_INFO, 0x2080_0a32);
        assert_eq!(CTRL_GPU_PROMOTE_CTX, 0x2080_012b);
        assert_eq!(CTRL_DMA_INVALIDATE_TLB, 0x2080_2502);
        assert_eq!(CTRL_GPFIFO_SCHEDULE, 0xa06c_0101);
        assert_eq!(CTRL_GET_WORK_SUBMIT_TOKEN, 0xc36f_0108);
        assert_eq!(GR_CTX_BUF_INFO_SIZE, 1600);
    }

    #[test]
    fn struct_sizes_and_offsets_match_535_113_01() {
        // NV_VASPACE_ALLOCATION_PARAMETERS
        assert_eq!(size_of::<VaSpaceAllocParams>(), VASPACE_ALLOC_SIZE);
        assert_eq!(offset_of!(VaSpaceAllocParams, index), 0);
        assert_eq!(offset_of!(VaSpaceAllocParams, flags), 4);
        assert_eq!(offset_of!(VaSpaceAllocParams, va_size), 8);
        assert_eq!(offset_of!(VaSpaceAllocParams, va_start_internal), 16);
        assert_eq!(offset_of!(VaSpaceAllocParams, va_limit_internal), 24);
        assert_eq!(offset_of!(VaSpaceAllocParams, big_page_size), 32);
        assert_eq!(offset_of!(VaSpaceAllocParams, va_base), 40);

        // rpc_set_page_directory_v1E_05
        assert_eq!(size_of::<SetPageDirectoryParams>(), SET_PAGE_DIRECTORY_SIZE);
        assert_eq!(offset_of!(SetPageDirectoryParams, h_client), 0);
        assert_eq!(offset_of!(SetPageDirectoryParams, h_device), 4);
        assert_eq!(offset_of!(SetPageDirectoryParams, pasid), 8);
        assert_eq!(offset_of!(SetPageDirectoryParams, phys_address), 16);
        assert_eq!(offset_of!(SetPageDirectoryParams, num_entries), 24);
        assert_eq!(offset_of!(SetPageDirectoryParams, flags), 28);
        assert_eq!(offset_of!(SetPageDirectoryParams, h_vaspace), 32);
        assert_eq!(offset_of!(SetPageDirectoryParams, ch_id), 36);
        assert_eq!(offset_of!(SetPageDirectoryParams, sub_device_id), 40);
        assert_eq!(offset_of!(SetPageDirectoryParams, params_pasid), 44);

        // NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS
        assert_eq!(size_of::<ChannelGroupAllocParams>(), CHANNEL_GROUP_ALLOC_SIZE);
        assert_eq!(offset_of!(ChannelGroupAllocParams, h_object_error), 0);
        assert_eq!(offset_of!(ChannelGroupAllocParams, h_object_ecc_error), 4);
        assert_eq!(offset_of!(ChannelGroupAllocParams, h_vaspace), 8);
        assert_eq!(offset_of!(ChannelGroupAllocParams, engine_type), 12);
        assert_eq!(offset_of!(ChannelGroupAllocParams, b_is_calling_context_vgpu_plugin), 16);

        // NV_CTXSHARE_ALLOCATION_PARAMETERS
        assert_eq!(size_of::<ContextShareAllocParams>(), CONTEXT_SHARE_ALLOC_SIZE);
        assert_eq!(offset_of!(ContextShareAllocParams, h_vaspace), 0);
        assert_eq!(offset_of!(ContextShareAllocParams, flags), 4);
        assert_eq!(offset_of!(ContextShareAllocParams, subctx_id), 8);

        // NV_MEMORY_DESC_PARAMS
        assert_eq!(size_of::<MemoryDescParams>(), MEMORY_DESC_SIZE);
        assert_eq!(offset_of!(MemoryDescParams, base), 0);
        assert_eq!(offset_of!(MemoryDescParams, size), 8);
        assert_eq!(offset_of!(MemoryDescParams, address_space), 16);
        assert_eq!(offset_of!(MemoryDescParams, cache_attrib), 20);

        // NV_CHANNEL_ALLOC_PARAMS (535.113.01)
        assert_eq!(size_of::<GpFifoAllocParams>(), GPFIFO_ALLOC_SIZE);
        assert_eq!(offset_of!(GpFifoAllocParams, gp_fifo_offset), 8);
        assert_eq!(offset_of!(GpFifoAllocParams, gp_fifo_entries), 16);
        assert_eq!(offset_of!(GpFifoAllocParams, flags), 20);
        assert_eq!(offset_of!(GpFifoAllocParams, h_context_share), 24);
        assert_eq!(offset_of!(GpFifoAllocParams, h_vaspace), 28);
        assert_eq!(offset_of!(GpFifoAllocParams, h_userd_memory), 32);
        assert_eq!(offset_of!(GpFifoAllocParams, userd_offset), 64);
        assert_eq!(offset_of!(GpFifoAllocParams, engine_type), 128);
        assert_eq!(offset_of!(GpFifoAllocParams, cid), 132);
        assert_eq!(offset_of!(GpFifoAllocParams, sub_device_id), 136);
        assert_eq!(offset_of!(GpFifoAllocParams, h_object_ecc_error), 140);
        assert_eq!(offset_of!(GpFifoAllocParams, instance_mem), 144);
        assert_eq!(offset_of!(GpFifoAllocParams, userd_mem), 168);
        assert_eq!(offset_of!(GpFifoAllocParams, ramfc_mem), 192);
        assert_eq!(offset_of!(GpFifoAllocParams, mthdbuf_mem), 216);
        assert_eq!(offset_of!(GpFifoAllocParams, h_phys_channel_group), 240);
        assert_eq!(offset_of!(GpFifoAllocParams, internal_flags), 244);
        assert_eq!(offset_of!(GpFifoAllocParams, error_notifier_mem), 248);
        assert_eq!(offset_of!(GpFifoAllocParams, ecc_error_notifier_mem), 272);
        assert_eq!(offset_of!(GpFifoAllocParams, process_id), 296);
        assert_eq!(offset_of!(GpFifoAllocParams, sub_process_id), 300);
        assert_eq!(offset_of!(GpFifoAllocParams, encrypt_iv), 304);
        assert_eq!(offset_of!(GpFifoAllocParams, decrypt_iv), 316);
        assert_eq!(offset_of!(GpFifoAllocParams, hmac_nonce), 328);

        // NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY & PARAMS
        assert_eq!(size_of::<PromoteCtxEntry>(), PROMOTE_CTX_ENTRY_SIZE);
        assert_eq!(offset_of!(PromoteCtxEntry, gpu_phys_addr), 0);
        assert_eq!(offset_of!(PromoteCtxEntry, gpu_virt_addr), 8);
        assert_eq!(offset_of!(PromoteCtxEntry, size), 16);
        assert_eq!(offset_of!(PromoteCtxEntry, phys_attr), 24);
        assert_eq!(offset_of!(PromoteCtxEntry, buffer_id), 28);
        assert_eq!(offset_of!(PromoteCtxEntry, b_initialize), 30);
        assert_eq!(offset_of!(PromoteCtxEntry, b_nonmapped), 31);

        assert_eq!(size_of::<PromoteCtxParams>(), PROMOTE_CTX_PARAMS_SIZE);
        assert_eq!(offset_of!(PromoteCtxParams, engine_type), 0);
        assert_eq!(offset_of!(PromoteCtxParams, h_chan_client), 12);
        assert_eq!(offset_of!(PromoteCtxParams, h_object), 16);
        assert_eq!(offset_of!(PromoteCtxParams, virt_address), 24);
        assert_eq!(offset_of!(PromoteCtxParams, size), 32);
        assert_eq!(offset_of!(PromoteCtxParams, entry_count), 40);
        assert_eq!(offset_of!(PromoteCtxParams, promote_entry), 48);

        // Small control params
        assert_eq!(size_of::<GpFifoScheduleParams>(), GPFIFO_SCHEDULE_SIZE);
        assert_eq!(size_of::<WorkSubmitTokenParams>(), WORK_SUBMIT_TOKEN_SIZE);
        assert_eq!(size_of::<InvalidateTlbParams>(), INVALIDATE_TLB_SIZE);
    }

    #[test]
    fn rpc_payload_serialization_matches_expected_bytes() {
        let vas = VaSpaceAllocParams::externally_owned_49bit().to_bytes();
        assert_eq!(rd32(&vas, 0), Some(0));
        assert_eq!(rd32(&vas, 4), Some(VASPACE_FLAGS_IS_EXTERNALLY_OWNED));
        assert_eq!(rd64(&vas, 8), Some(1u64 << 49));
        assert_eq!(rd32(&vas, 32), Some(64 * 1024));

        let pd = SetPageDirectoryParams::ampere_sysmem_coh(0xc1, 0xde, 0x90, 0x0001_2345_0000).to_bytes();
        assert_eq!(rd32(&pd, 0), Some(0xc1));
        assert_eq!(rd32(&pd, 4), Some(0xde));
        assert_eq!(rd64(&pd, 16), Some(0x0001_2345_0000));
        assert_eq!(rd32(&pd, 24), Some(4));
        assert_eq!(rd32(&pd, 28), Some(0x09));
        assert_eq!(rd32(&pd, 32), Some(0x90));

        let grp = ChannelGroupAllocParams::graphics().to_bytes();
        assert_eq!(rd32(&grp, 12), Some(ENGINE_TYPE_GRAPHICS));
        assert_eq!(grp[16], 0);

        let ctx = ContextShareAllocParams::sync(0x90).to_bytes();
        assert_eq!((rd32(&ctx, 0), rd32(&ctx, 4), rd32(&ctx, 8)), (Some(0x90), Some(0), Some(0)));

        let ch = GpFifoAllocParams::ampere_compute(
            0x67,
            0x0010_0000_0000,
            4096,
            0x8000_1000,
            0x8000_2000,
            0x8001_0000,
            0x5000,
        )
        .to_bytes();
        assert_eq!(rd64(&ch, 8), Some(0x0010_0000_0000));
        assert_eq!(rd32(&ch, 16), Some(4096));
        assert_eq!(rd32(&ch, 24), Some(0x67));
        assert_eq!(rd32(&ch, 28), Some(0)); // hVASpace must be 0 in TSG
        assert_eq!(rd32(&ch, 128), Some(ENGINE_TYPE_GRAPHICS));
        assert_eq!((rd64(&ch, 144), rd64(&ch, 152), rd32(&ch, 160)), (Some(0x8000_1000), Some(4096), Some(1)));
        assert_eq!((rd64(&ch, 168), rd64(&ch, 176), rd32(&ch, 184)), (Some(0x8000_2000), Some(512), Some(1)));
        assert_eq!((rd64(&ch, 192), rd64(&ch, 200), rd32(&ch, 208)), (Some(0x8000_1000), Some(512), Some(1)));
        assert_eq!((rd64(&ch, 216), rd64(&ch, 224), rd32(&ch, 232)), (Some(0x8001_0000), Some(0x5000), Some(1)));
        assert_eq!(rd32(&ch, 244), Some(0x15));

        let mut prom = PromoteCtxParams::new_graphics(0xc1, 0xa0);
        prom.push(PromoteCtxEntry::initialized(PROMOTE_BUF_ID_PATCH, 0x9000_0000, 0x18_0000_0000, 0x4000)).unwrap();
        prom.push(PromoteCtxEntry::va_only(PROMOTE_BUF_ID_BUFFER_BUNDLE_CB, 0x18_0100_0000)).unwrap();
        let pb = prom.to_bytes();
        assert_eq!(rd32(&pb, 0), Some(ENGINE_TYPE_GRAPHICS));
        assert_eq!(rd32(&pb, 12), Some(0xc1));
        assert_eq!(rd32(&pb, 16), Some(0xa0));
        assert_eq!(rd32(&pb, 40), Some(2));
        // Entry 0 at +48
        assert_eq!(rd64(&pb, 48), Some(0x9000_0000));
        assert_eq!(rd64(&pb, 56), Some(0x18_0000_0000));
        assert_eq!(rd64(&pb, 64), Some(0x4000));
        assert_eq!(rd32(&pb, 72), Some(5));
        assert_eq!(rd16(&pb, 76), Some(PROMOTE_BUF_ID_PATCH));
        assert_eq!((pb[78], pb[79]), (1, 0));
        // Entry 1 at +80
        assert_eq!(rd64(&pb, 80), Some(0));
        assert_eq!(rd64(&pb, 88), Some(0x18_0100_0000));
        assert_eq!(rd16(&pb, 108), Some(PROMOTE_BUF_ID_BUFFER_BUNDLE_CB));
        assert_eq!((pb[110], pb[111]), (0, 0));

        assert_eq!(GpFifoScheduleParams::enable().to_bytes(), [1, 0]);
        let tok = WorkSubmitTokenParams::from_bytes(&0x0000_0042u32.to_le_bytes()).unwrap();
        assert_eq!(tok.work_submit_token, 0x42);

        let tlb = InvalidateTlbParams::new(0xc1, 0xde, 0x90).to_bytes();
        assert_eq!((rd32(&tlb, 0), rd32(&tlb, 4), rd32(&tlb, 8), rd32(&tlb, 12)), (Some(0xc1), Some(0xde), Some(1), Some(0x90)));
    }

    #[test]
    fn gr_ctx_buf_info_parse_and_promote_order() {
        let mut raw = [0u8; GR_CTX_BUF_INFO_SIZE];
        wr32(&mut raw, 0, 0x10_0000); // MAIN size
        wr32(&mut raw, 4, 0x1000);
        wr32(&mut raw, 0x10 * 8, 0x4000); // PATCH size
        let info = GrCtxBufSizes::parse(&raw).unwrap();
        assert_eq!(info.size(0), 0x10_0000);
        assert_eq!(info.alignment(0), 0x1000);
        assert_eq!(info.size(0x10), 0x4000);
        // MAIN must be promoted last with +2 MiB headroom.
        let last = GR_CTX_PROMOTE_ORDER.last().unwrap();
        assert_eq!(last.buffer_id, PROMOTE_BUF_ID_MAIN);
        assert_eq!(last.extra_headroom, 0x20_0000);
    }

    #[test]
    fn bar0_tlb_invalidate_writes_pdb_and_polls_trigger() {
        struct MockMmio {
            writes: [(u32, u32); 4],
            n: usize,
            reads: u32,
        }
        impl Mmio for MockMmio {
            fn read(&mut self, offset: u32) -> u32 {
                assert_eq!(offset, BAR0_MMU_INVALIDATE);
                self.reads += 1;
                if self.reads < 2 { 1 << 31 } else { 0 }
            }
            fn write(&mut self, offset: u32, value: u32) {
                self.writes[self.n] = (offset, value);
                self.n += 1;
            }
        }
        struct NoClock;
        impl Clock for NoClock {
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut m = MockMmio { writes: [(0, 0); 4], n: 0, reads: 0 };
        let pd3 = 0x0000_0123_4567_8000u64;
        bar0_invalidate_tlb(&mut m, &mut NoClock, pd3).unwrap();
        assert_eq!(m.n, 3);
        assert_eq!(m.writes[0], (BAR0_MMU_INVALIDATE_PDB, (((pd3 >> 12) as u32) << 4) | 2));
        assert_eq!(m.writes[1], (BAR0_MMU_INVALIDATE_UPPER_PDB, (pd3 >> 40) as u32));
        assert_eq!(m.writes[2], (BAR0_MMU_INVALIDATE, MMU_INVALIDATE_TRIGGER_ALL));
        assert_eq!(m.reads, 2);
    }
}
