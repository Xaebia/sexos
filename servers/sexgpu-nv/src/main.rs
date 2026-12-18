// SPDX-License-Identifier: GPL-3.0-only
//! sexgpu-nv: SexOS's NVIDIA GPU service, a ring-3 server (no nouveau, no Linux bridge).
//!
//! Stage N4b of docs/handoff/NVIDIA_GSP_BRINGUP_2026_11_19.md: boot NVIDIA's GSP-RM
//! firmware on the GPU's RISC-V management core, with the logic in `crates/sex-gpu-nv`.
//! BOOT starts this service only from the "SexOS with NVIDIA GPU" boot entry; it then
//! leaves the GPU powered and hands over (`sex_pdx::nvidia_gpu`):
//! - the GPU's lease: all 16 MiB of BAR0, the memory and bus-master command bits, and
//!   the BAR addresses GSP-RM must be told;
//! - a 64 MiB DMA pool, inside the service's IOMMU domain;
//! - the firmware pack (`NVGSP.PAK`, the four pinned 535.113.01 files).
//!
//! Boot log, one line per step so a run on the x17 says how far it got:
//! `[sexgpu-nv.start]`, `[nvidia.gpu] vendor= device= bar0= bar1= bar3= bus=`,
//! `[nvidia.firmware] file= bytes= sha256=ok`, `[nvidia.gsp] step=<name> ...` for each of
//! chip, vbios, layout, prepare, fwsec_frts, riscv, booter, init_done,
//! then `[nvidia.gsp.ready] ...` or `[nvidia.gsp.failed] step=<name> reason=...`.
//! After that (stage N4c) it asks GSP-RM what it found and opens its own RM objects:
//! `[nvidia.rm] name="..." vram_mib= ...`, `[nvidia.rm.device]`, `[nvidia.rm.display] heads= ...`,
//! `[nvidia.rm.ready]`, or `[nvidia.rm.failed] step= reason=`.
//! Without a GPU it logs `[sexgpu-nv.idle] gpu=none`. Afterwards it sleeps in
//! `sys_wait_self` and answers messages with "not yet" (display is stage N5).
#![no_std]
#![no_main]

use sex_gpu_nv::boot::{self, Config, Firmware, Memory, Report, Sizes, Step};
use sex_gpu_nv::compute_ring::{ComputeRingConfig, ComputeSubmitRing, RingError};
use sex_gpu_nv::compute_rm::{
    self, ChannelGroupAllocParams, ComputeChannelHandles, ContextShareAllocParams,
    GpFifoAllocParams, GpFifoScheduleParams, InvalidateTlbParams, PromoteCtxEntry,
    PromoteCtxParams, SetPageDirectoryParams, VaSpaceAllocParams,
};
use sex_gpu_nv::gmmu::{PageTableArena, PdeAperture, PointerPolicy, PteAperture, PAGE_SIZE_4K};
use sex_gpu_nv::pack::{self, Pack};
use sex_gpu_nv::pushbuf::{self, PushBuf};
use sex_gpu_nv::rm::{self, Session, StaticInfo};
use sex_gpu_nv::sm86_sass;
use sex_gpu_nv::{chip::Chip, rpc::SystemInfo, Clock, Mmio};
use sex_gl::sexos_surface::{
    PdxSwapchainState, OP_SWAPCHAIN_PRESENT, OP_SWAPCHAIN_QUERY_CAPS, OP_SWAPCHAIN_REGISTER_IMAGE,
};
use sex_pdx::memory_region::{DMA_ADDRESS, QUERY_VIEW, READ, WRITE};
use sex_pdx::nvidia_gpu as n;
use sex_pdx::pci_command as c;
use sex_pdx::serial_record as log;
use core::sync::atomic::{fence, AtomicU64, Ordering};

const HEAP_BYTES: usize = 64 * 1024;
#[repr(align(4096))]
#[allow(dead_code)]
struct HeapBytes([u8; HEAP_BYTES]);
static mut HEAP: HeapBytes = HeapBytes([0; HEAP_BYTES]);
#[global_allocator]
static ALLOCATOR: linked_list_allocator::LockedHeap = linked_list_allocator::LockedHeap::empty();

/// The VBIOS copy (the PROM window is 1 MiB) and the RPC scratch (two messages).
static mut VBIOS: [u8; 1 << 20] = [0; 1 << 20];
static mut SCRATCH: [u8; 2 * sex_gpu_nv::msgq::MAX_MSG] = [0; 2 * sex_gpu_nv::msgq::MAX_MSG];

/// GSP-RM 535 is waited for this long after Booter starts it (nouveau allows seconds).
const INIT_POLLS: u32 = 500_000; // x 10 us = 5 s
/// `GSP_SET_SYSTEM_INFO.maxUserVa`: the top of a 47-bit user address space, as nouveau.
const MAX_USER_VA: u64 = 0x7fff_ffff_f000;

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    log!("[sexgpu-nv.panic] {}", info);
    park()
}

/// VK_SEXOS_surface PDX swapchain state (zero-alloc, bounded 8-image table).
static mut SWAPCHAIN_STATE: PdxSwapchainState =
    PdxSwapchainState::new_unchecked(PdxSwapchainState::default_rtx_caps());

/// Bounded wait when unmapping a slab that still has a recent GPU fence in flight.
const UNMAP_FENCE_POLLS: u32 = 10_000; // x 10 us = 100 ms

mod va_mapper {
    use sex_gpu_nv::gmmu::{
        Pde, PdeAperture, PageSize, PointerPolicy, Pte, PteAperture, VaIndices, WalkResult,
        ENTRY_VALID_LEAF, PAGE_SIZE_4K,
    };
    use sex_pdx::nvidia_gpu as n;

    /// Private channel/control GPU VA range reserved by `sexgpu-nv` (`VA_GPFIFO..VA_GRCTX`).
    /// External PDX callers must never target this range via DMA copy or external QMD submit.
    pub const VA_CHANNEL_PRIVATE_BASE: u64 = 0x0000_0010_0000_0000;
    pub const VA_CHANNEL_PRIVATE_END: u64 = 0x0000_0020_0000_0000;

    #[inline]
    fn rd64(b: &[u8], o: usize) -> Option<u64> {
        let end = o.checked_add(8)?;
        let slice = b.get(o..end)?;
        Some(u64::from_le_bytes(slice.try_into().ok()?))
    }

    #[inline]
    fn wr64(b: &mut [u8], o: usize, v: u64) {
        if let Some(end) = o.checked_add(8) {
            if let Some(slice) = b.get_mut(o..end) {
                slice.copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    #[inline]
    pub const fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let a_end = a_start.saturating_add(a_len);
        let b_end = b_start.saturating_add(b_len);
        a_start < b_end && b_start < a_end
    }

    #[inline]
    pub const fn is_private_channel_va(va: u64, len_bytes: u64) -> bool {
        ranges_overlap(
            va,
            len_bytes,
            VA_CHANNEL_PRIVATE_BASE,
            VA_CHANNEL_PRIVATE_END - VA_CHANNEL_PRIVATE_BASE,
        )
    }

    #[inline]
    pub const fn is_dynamic_slab_va(va: u64, len_bytes: u64) -> bool {
        ranges_overlap(
            va,
            len_bytes,
            n::GPU_DYNAMIC_SLAB_VA_BASE,
            n::GPU_DYNAMIC_SLAB_VA_LIMIT - n::GPU_DYNAMIC_SLAB_VA_BASE,
        )
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SlabMapError {
        InvalidCaller,
        InvalidAlignment,
        InvalidLength,
        InvalidFlags,
        BusOutOfBounds,
        OverlappingBusRange,
        TableFull,
        VaWindowExhausted,
        PageTableOom,
        AlreadyMapped,
        NotFound,
        PermissionDenied,
        SlabBusy,
        CorruptPageTable,
    }

    impl SlabMapError {
        pub const fn to_reply_err(self) -> u8 {
            match self {
                Self::InvalidCaller | Self::PermissionDenied => n::GPU_REPLY_ERR_SLAB_PERMISSION,
                Self::InvalidAlignment => n::GPU_REPLY_ERR_BAD_ALIGNMENT,
                Self::InvalidLength => n::GPU_REPLY_ERR_BAD_LENGTH,
                Self::InvalidFlags => n::GPU_REPLY_ERR_INVALID_REQ,
                Self::BusOutOfBounds | Self::VaWindowExhausted => n::GPU_REPLY_ERR_BAD_VA,
                Self::OverlappingBusRange | Self::AlreadyMapped => n::GPU_REPLY_ERR_SLAB_OVERLAP,
                Self::TableFull | Self::PageTableOom => n::GPU_REPLY_ERR_SLAB_TABLE_FULL,
                Self::NotFound => n::GPU_REPLY_ERR_SLAB_NOT_FOUND,
                Self::SlabBusy => n::GPU_REPLY_ERR_SLAB_BUSY,
                Self::CorruptPageTable => n::GPU_REPLY_ERR_NOT_READY,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct GpuSlabSlot {
        pub active: bool,
        pub owner_pd: u32,
        pub generation: u32,
        pub bus_addr: u64,
        pub gpu_va: u64,
        pub len_bytes: u32,
        pub flags: u8,
        pub last_fence_seq: u64,
    }

    impl GpuSlabSlot {
        pub const EMPTY: Self = Self {
            active: false,
            owner_pd: 0,
            generation: 0,
            bus_addr: 0,
            gpu_va: 0,
            len_bytes: 0,
            flags: 0,
            last_fence_seq: 0,
        };
    }

    /// Fixed-capacity dynamic Ampere GMMU v2 VA mapper for client IOMMU-lent slabs.
    ///
    /// Manages `[va_base, va_limit)` inside the GPU's externally-owned 5-level page table
    /// arena, enforcing per-PD ownership, non-overlapping bus and VA allocations, monotonic
    /// generation tags against ABA reuse, atomic preflighting, and clean leaf PTE zeroing.
    pub struct GpuVaMapper<'a> {
        pt_buf: &'a mut [u8],
        pt_bus_base: u64,
        capacity_pages: usize,
        used_pages: usize,
        va_base: u64,
        va_limit: u64,
        slots: [GpuSlabSlot; n::GPU_SLAB_MAX_SLOTS as usize],
        active_count: usize,
    }

    impl<'a> GpuVaMapper<'a> {
        pub fn new(
            pt_buf: &'a mut [u8],
            pt_bus_base: u64,
            used_pages: usize,
            va_base: u64,
            va_limit: u64,
        ) -> Result<Self, SlabMapError> {
            let page_mask = (PAGE_SIZE_4K as u64) - 1;
            if (pt_bus_base & page_mask) != 0 || (va_base & page_mask) != 0 || (va_limit & page_mask) != 0 {
                return Err(SlabMapError::InvalidAlignment);
            }
            if va_base == 0 || va_base >= va_limit || va_limit - 1 > n::GPU_VA_MAX_40BIT {
                return Err(SlabMapError::VaWindowExhausted);
            }
            let capacity_pages = pt_buf.len() / PAGE_SIZE_4K;
            if used_pages == 0 || used_pages > capacity_pages {
                return Err(SlabMapError::PageTableOom);
            }
            Ok(Self {
                pt_buf,
                pt_bus_base,
                capacity_pages,
                used_pages,
                va_base,
                va_limit,
                slots: [GpuSlabSlot::EMPTY; n::GPU_SLAB_MAX_SLOTS as usize],
                active_count: 0,
            })
        }

        #[inline]
        pub const fn pd3_bus_addr(&self) -> u64 {
            self.pt_bus_base
        }

        #[allow(dead_code)]
        #[inline]
        pub const fn active_count(&self) -> usize {
            self.active_count
        }

        #[inline]
        pub const fn used_pt_pages(&self) -> usize {
            self.used_pages
        }

        #[inline]
        pub const fn capacity_pt_pages(&self) -> usize {
            self.capacity_pages
        }

        #[allow(dead_code)]
        #[inline]
        pub fn slot_snapshot(&self, slab_id: u16) -> Option<GpuSlabSlot> {
            self.slots.get(slab_id as usize).copied()
        }

        /// Map one static 4 KiB page during channel bring-up (e.g. GR context buffers).
        pub fn map_static_4k_page(&mut self, va: u64, pa: u64) -> Result<(), SlabMapError> {
            self.map_4k_page(va, pa)
        }

        /// Verify `(caller_pd, slab_id, generation)` and return the highest GPU fence
        /// sequence associated with this slab before unmapping.
        pub fn check_unmap_ready(
            &self,
            caller_pd: u32,
            slab_id: u16,
            generation: u32,
        ) -> Result<u64, SlabMapError> {
            if caller_pd == 0 {
                return Err(SlabMapError::InvalidCaller);
            }
            let Some(slot) = self.slots.get(slab_id as usize) else {
                return Err(SlabMapError::NotFound);
            };
            if !slot.active {
                return Err(SlabMapError::NotFound);
            }
            if slot.owner_pd != caller_pd {
                return Err(SlabMapError::PermissionDenied);
            }
            if generation == 0 || slot.generation != generation {
                return Err(SlabMapError::NotFound);
            }
            Ok(slot.last_fence_seq)
        }

        /// Map a 4 KiB-aligned IOMMU-lent `(bus_addr, len_bytes, flags)` slab for `caller_pd`.
        pub fn map_slab(
            &mut self,
            caller_pd: u32,
            bus_addr: u64,
            len_bytes: u32,
            flags: u8,
        ) -> Result<(u16, u32, u64), SlabMapError> {
            if caller_pd == 0 {
                return Err(SlabMapError::InvalidCaller);
            }
            if (flags & !n::GPU_SLAB_FLAGS_VALID) != 0 {
                return Err(SlabMapError::InvalidFlags);
            }
            if (flags & (n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE)) == 0 {
                return Err(SlabMapError::InvalidFlags);
            }
            let page_mask = (PAGE_SIZE_4K as u64) - 1;
            if len_bytes == 0
                || len_bytes > n::GPU_MAX_SLAB_BYTES
                || ((len_bytes as u64) & page_mask) != 0
            {
                return Err(SlabMapError::InvalidLength);
            }
            if bus_addr == 0 {
                return Err(SlabMapError::BusOutOfBounds);
            }
            if (bus_addr & page_mask) != 0 {
                return Err(SlabMapError::InvalidAlignment);
            }
            let len_u64 = len_bytes as u64;
            let Some(bus_end_m1) = bus_addr.checked_add(len_u64 - 1) else {
                return Err(SlabMapError::BusOutOfBounds);
            };
            if bus_end_m1 > n::GPU_BUS_ADDR_MAX_52BIT {
                return Err(SlabMapError::BusOutOfBounds);
            }

            // Reject overlapping physical/bus mappings across all active slots.
            for slot in self.slots.iter() {
                if slot.active && ranges_overlap(bus_addr, len_u64, slot.bus_addr, slot.len_bytes as u64) {
                    return Err(SlabMapError::OverlappingBusRange);
                }
            }

            let Some(slot_idx) = self.slots.iter().position(|s| !s.active) else {
                return Err(SlabMapError::TableFull);
            };
            let gpu_va = self.find_free_va_range(len_u64)?;
            let pages = (len_bytes as usize) / PAGE_SIZE_4K;

            self.preflight_map_4k_range(gpu_va, pages)?;

            for i in 0..pages {
                let off = (i * PAGE_SIZE_4K) as u64;
                if let Err(err) = self.map_4k_page(gpu_va + off, bus_addr + off) {
                    for j in 0..i {
                        let rb_off = (j * PAGE_SIZE_4K) as u64;
                        let _ = self.clear_4k_pte(gpu_va + rb_off);
                    }
                    return Err(err);
                }
            }

            let prev_gen = self.slots[slot_idx].generation;
            let next_gen = if prev_gen == 0 || prev_gen >= n::GPU_SLAB_GEN_MASK_20 {
                1
            } else {
                prev_gen + 1
            };

            self.slots[slot_idx] = GpuSlabSlot {
                active: true,
                owner_pd: caller_pd,
                generation: next_gen,
                bus_addr,
                gpu_va,
                len_bytes,
                flags,
                last_fence_seq: 0,
            };
            self.active_count += 1;
            Ok((slot_idx as u16, next_gen, gpu_va))
        }

        /// Unmap `(caller_pd, slab_id, generation)` once `completed_fence_seq >= last_fence_seq`,
        /// clearing every leaf 4 KiB PTE to `0` and freeing the VA slot.
        pub fn unmap_slab(
            &mut self,
            caller_pd: u32,
            slab_id: u16,
            generation: u32,
            completed_fence_seq: u64,
        ) -> Result<(), SlabMapError> {
            let wait_seq = self.check_unmap_ready(caller_pd, slab_id, generation)?;
            if completed_fence_seq < wait_seq {
                return Err(SlabMapError::SlabBusy);
            }
            let slot = self.slots[slab_id as usize];
            let pages = (slot.len_bytes as usize) / PAGE_SIZE_4K;
            for i in 0..pages {
                let off = (i * PAGE_SIZE_4K) as u64;
                self.clear_4k_pte(slot.gpu_va + off)?;
            }
            let slot_mut = &mut self.slots[slab_id as usize];
            slot_mut.active = false;
            slot_mut.owner_pd = 0;
            slot_mut.bus_addr = 0;
            slot_mut.gpu_va = 0;
            slot_mut.len_bytes = 0;
            slot_mut.flags = 0;
            slot_mut.last_fence_seq = 0;
            // Preserve `slot_mut.generation` so next allocation strictly increments it.
            self.active_count = self.active_count.saturating_sub(1);
            Ok(())
        }

        /// Verify `[gpu_va, gpu_va + len_bytes)` lies inside a single active slab owned by
        /// `caller_pd` with `req_flags` permitted, returning its `slab_id`.
        pub fn authorize_range(
            &self,
            caller_pd: u32,
            gpu_va: u64,
            len_bytes: u64,
            req_flags: u8,
        ) -> Result<u16, SlabMapError> {
            if caller_pd == 0 {
                return Err(SlabMapError::InvalidCaller);
            }
            if len_bytes == 0 {
                return Err(SlabMapError::InvalidLength);
            }
            let Some(end) = gpu_va.checked_add(len_bytes) else {
                return Err(SlabMapError::BusOutOfBounds);
            };
            for (idx, slot) in self.slots.iter().enumerate() {
                if !slot.active {
                    continue;
                }
                let slot_end = slot.gpu_va + (slot.len_bytes as u64);
                if gpu_va >= slot.gpu_va && end <= slot_end {
                    if slot.owner_pd != caller_pd {
                        return Err(SlabMapError::PermissionDenied);
                    }
                    if (slot.flags & req_flags) != req_flags {
                        return Err(SlabMapError::PermissionDenied);
                    }
                    return Ok(idx as u16);
                }
            }
            Err(SlabMapError::NotFound)
        }

        /// Record that GPU submission fence `fence_seq` references `slab_id`.
        pub fn note_fence(&mut self, slab_id: u16, fence_seq: u64) {
            if let Some(slot) = self.slots.get_mut(slab_id as usize) {
                if slot.active && fence_seq > slot.last_fence_seq {
                    slot.last_fence_seq = fence_seq;
                }
            }
        }

        /// Walk `va` through the GMMU v2 page tables (for verification & diagnostics).
        #[allow(dead_code)]
        pub fn walk(&self, va: u64) -> Option<WalkResult> {
            let idx = VaIndices::split(va)?;
            let pd2_off = self.decode_child_offset(rd64(self.pt_buf, idx.pd3 * 8)?)?;
            let pd1_off = self.decode_child_offset(rd64(self.pt_buf, pd2_off + idx.pd2 * 8)?)?;
            let pd0_off = self.decode_child_offset(rd64(self.pt_buf, pd1_off + idx.pd1 * 8)?)?;

            let pd0_lo = rd64(self.pt_buf, pd0_off + idx.pd0 * 16)?;
            if (pd0_lo & ENTRY_VALID_LEAF) != 0 {
                let pte = Pte::decode(pd0_lo)?;
                return Some(WalkResult {
                    phys_addr: pte.phys_addr | idx.offset_2m,
                    aperture: pte.aperture,
                    page_size: PageSize::Huge2M,
                    volatile: pte.volatile,
                });
            }

            let pd0_hi = rd64(self.pt_buf, pd0_off + idx.pd0 * 16 + 8)?;
            let pte_table_off = self.decode_child_offset(pd0_hi)?;
            let pte_raw = rd64(self.pt_buf, pte_table_off + idx.pte_4k * 8)?;
            let pte = Pte::decode(pte_raw)?;
            Some(WalkResult {
                phys_addr: pte.phys_addr | idx.offset_4k,
                aperture: pte.aperture,
                page_size: PageSize::Small4K,
                volatile: pte.volatile,
            })
        }

        fn find_free_va_range(&self, len_bytes: u64) -> Result<u64, SlabMapError> {
            let page_mask = (PAGE_SIZE_4K as u64) - 1;
            let mut cand = self.va_base;
            'scan: loop {
                let Some(cand_end) = cand.checked_add(len_bytes) else {
                    return Err(SlabMapError::VaWindowExhausted);
                };
                if cand_end > self.va_limit {
                    return Err(SlabMapError::VaWindowExhausted);
                }
                for slot in self.slots.iter() {
                    if !slot.active {
                        continue;
                    }
                    let slot_len = slot.len_bytes as u64;
                    if ranges_overlap(cand, len_bytes, slot.gpu_va, slot_len) {
                        let next = (slot.gpu_va + slot_len + page_mask) & !page_mask;
                        if next <= cand {
                            return Err(SlabMapError::VaWindowExhausted);
                        }
                        cand = next;
                        continue 'scan;
                    }
                }
                return Ok(cand);
            }
        }

        fn decode_child_offset(&self, raw: u64) -> Option<usize> {
            let pde = Pde::decode(raw)?;
            if pde.aperture != PdeAperture::SysmemCoherent {
                return None;
            }
            let rel = pde.table_addr.checked_sub(self.pt_bus_base)?;
            let page_idx = usize::try_from(rel / (PAGE_SIZE_4K as u64)).ok()?;
            if page_idx >= self.used_pages || (rel & 0xfff) != 0 {
                return None;
            }
            Some(rel as usize)
        }

        fn alloc_pt_page(&mut self) -> Result<(usize, u64), SlabMapError> {
            if self.used_pages >= self.capacity_pages {
                return Err(SlabMapError::PageTableOom);
            }
            let page_idx = self.used_pages;
            self.used_pages += 1;
            let off = page_idx * PAGE_SIZE_4K;
            self.pt_buf[off..off + PAGE_SIZE_4K].fill(0);
            let bus = self.pt_bus_base + (off as u64);
            Ok((off, bus))
        }

        fn ensure_child_table(&mut self, entry_off: usize) -> Result<usize, SlabMapError> {
            let cur = rd64(self.pt_buf, entry_off).unwrap_or(0);
            if cur != 0 {
                return self
                    .decode_child_offset(cur)
                    .ok_or(SlabMapError::CorruptPageTable);
            }
            let (off, bus) = self.alloc_pt_page()?;
            let raw = Pde::with_policy(bus, PdeAperture::SysmemCoherent, PointerPolicy::UvmVolatile)
                .encode()
                .ok_or(SlabMapError::CorruptPageTable)?;
            wr64(self.pt_buf, entry_off, raw);
            Ok(off)
        }

        fn preflight_map_4k_range(&self, va: u64, pages: usize) -> Result<(), SlabMapError> {
            if pages == 0 {
                return Err(SlabMapError::InvalidLength);
            }
            let last_va = va
                .checked_add(((pages as u64) - 1) * (PAGE_SIZE_4K as u64))
                .ok_or(SlabMapError::VaWindowExhausted)?;
            if VaIndices::split(last_va).is_none() {
                return Err(SlabMapError::VaWindowExhausted);
            }

            let mut missing = 0usize;
            let mut last_pd3 = usize::MAX;
            let mut last_pd2 = usize::MAX;
            let mut last_pd1 = usize::MAX;
            let mut last_pd0 = usize::MAX;

            let mut cur_va = va;
            while cur_va <= last_va {
                let idx = VaIndices::split(cur_va).ok_or(SlabMapError::VaWindowExhausted)?;
                let pd0_end_va = (cur_va | 0x1f_f000).min(last_va);
                let end_idx = VaIndices::split(pd0_end_va).ok_or(SlabMapError::VaWindowExhausted)?;

                let mut need_pd2 = false;
                let mut need_pd1 = false;
                let mut need_pd0 = false;
                let mut need_pte = false;
                let mut pte_tbl_off: Option<usize> = None;

                let pd3_raw = rd64(self.pt_buf, idx.pd3 * 8).unwrap_or(0);
                if pd3_raw == 0 {
                    need_pd2 = true;
                    need_pd1 = true;
                    need_pd0 = true;
                    need_pte = true;
                } else {
                    let pd2_off = self
                        .decode_child_offset(pd3_raw)
                        .ok_or(SlabMapError::CorruptPageTable)?;
                    let pd2_raw = rd64(self.pt_buf, pd2_off + idx.pd2 * 8).unwrap_or(0);
                    if pd2_raw == 0 {
                        need_pd1 = true;
                        need_pd0 = true;
                        need_pte = true;
                    } else {
                        let pd1_off = self
                            .decode_child_offset(pd2_raw)
                            .ok_or(SlabMapError::CorruptPageTable)?;
                        let pd1_raw = rd64(self.pt_buf, pd1_off + idx.pd1 * 8).unwrap_or(0);
                        if pd1_raw == 0 {
                            need_pd0 = true;
                            need_pte = true;
                        } else {
                            let pd0_off = self
                                .decode_child_offset(pd1_raw)
                                .ok_or(SlabMapError::CorruptPageTable)?;
                            let pd0_lo = rd64(self.pt_buf, pd0_off + idx.pd0 * 16).unwrap_or(0);
                            if (pd0_lo & ENTRY_VALID_LEAF) != 0 {
                                return Err(SlabMapError::AlreadyMapped);
                            }
                            let pd0_hi = rd64(self.pt_buf, pd0_off + idx.pd0 * 16 + 8).unwrap_or(0);
                            if pd0_hi == 0 {
                                need_pte = true;
                            } else {
                                let off = self
                                    .decode_child_offset(pd0_hi)
                                    .ok_or(SlabMapError::CorruptPageTable)?;
                                pte_tbl_off = Some(off);
                            }
                        }
                    }
                }

                if let Some(tbl_off) = pte_tbl_off {
                    for pte_i in idx.pte_4k..=end_idx.pte_4k {
                        if rd64(self.pt_buf, tbl_off + pte_i * 8).unwrap_or(0) != 0 {
                            return Err(SlabMapError::AlreadyMapped);
                        }
                    }
                }

                if idx.pd3 != last_pd3 {
                    if need_pd2 {
                        missing += 1;
                    }
                    last_pd3 = idx.pd3;
                    last_pd2 = usize::MAX;
                    last_pd1 = usize::MAX;
                    last_pd0 = usize::MAX;
                }
                if idx.pd2 != last_pd2 {
                    if need_pd1 {
                        missing += 1;
                    }
                    last_pd2 = idx.pd2;
                    last_pd1 = usize::MAX;
                    last_pd0 = usize::MAX;
                }
                if idx.pd1 != last_pd1 {
                    if need_pd0 {
                        missing += 1;
                    }
                    last_pd1 = idx.pd1;
                    last_pd0 = usize::MAX;
                }
                if idx.pd0 != last_pd0 {
                    if need_pte {
                        missing += 1;
                    }
                    last_pd0 = idx.pd0;
                }

                if pd0_end_va == last_va {
                    break;
                }
                cur_va = pd0_end_va + (PAGE_SIZE_4K as u64);
            }

            if self.used_pages.saturating_add(missing) > self.capacity_pages {
                return Err(SlabMapError::PageTableOom);
            }
            Ok(())
        }

        fn map_4k_page(&mut self, va: u64, pa: u64) -> Result<(), SlabMapError> {
            let idx = VaIndices::split(va).ok_or(SlabMapError::VaWindowExhausted)?;
            let leaf_raw = Pte::linear(pa, PteAperture::SysmemCoherent, true)
                .encode()
                .ok_or(SlabMapError::BusOutOfBounds)?;

            let pd2_off = self.ensure_child_table(idx.pd3 * 8)?;
            let pd1_off = self.ensure_child_table(pd2_off + idx.pd2 * 8)?;
            let pd0_off = self.ensure_child_table(pd1_off + idx.pd1 * 8)?;

            let pd0_lo_off = pd0_off + idx.pd0 * 16;
            let pd0_hi_off = pd0_lo_off + 8;
            let cur_lo = rd64(self.pt_buf, pd0_lo_off).unwrap_or(0);
            if (cur_lo & ENTRY_VALID_LEAF) != 0 {
                return Err(SlabMapError::AlreadyMapped);
            }
            let cur_hi = rd64(self.pt_buf, pd0_hi_off).unwrap_or(0);
            let pte_table_off = if cur_hi != 0 {
                self.decode_child_offset(cur_hi)
                    .ok_or(SlabMapError::CorruptPageTable)?
            } else {
                let (off, bus) = self.alloc_pt_page()?;
                let raw = Pde::with_policy(bus, PdeAperture::SysmemCoherent, PointerPolicy::UvmVolatile)
                    .encode()
                    .ok_or(SlabMapError::CorruptPageTable)?;
                wr64(self.pt_buf, pd0_hi_off, raw);
                off
            };

            let pte_off = pte_table_off + idx.pte_4k * 8;
            if rd64(self.pt_buf, pte_off).unwrap_or(0) != 0 {
                return Err(SlabMapError::AlreadyMapped);
            }
            wr64(self.pt_buf, pte_off, leaf_raw);
            Ok(())
        }

        fn clear_4k_pte(&mut self, va: u64) -> Result<(), SlabMapError> {
            let idx = VaIndices::split(va).ok_or(SlabMapError::VaWindowExhausted)?;
            let pd2_off = rd64(self.pt_buf, idx.pd3 * 8)
                .and_then(|r| self.decode_child_offset(r))
                .ok_or(SlabMapError::CorruptPageTable)?;
            let pd1_off = rd64(self.pt_buf, pd2_off + idx.pd2 * 8)
                .and_then(|r| self.decode_child_offset(r))
                .ok_or(SlabMapError::CorruptPageTable)?;
            let pd0_off = rd64(self.pt_buf, pd1_off + idx.pd1 * 8)
                .and_then(|r| self.decode_child_offset(r))
                .ok_or(SlabMapError::CorruptPageTable)?;
            let pd0_lo = rd64(self.pt_buf, pd0_off + idx.pd0 * 16).unwrap_or(0);
            if (pd0_lo & ENTRY_VALID_LEAF) != 0 {
                return Err(SlabMapError::CorruptPageTable);
            }
            let pd0_hi = rd64(self.pt_buf, pd0_off + idx.pd0 * 16 + 8)
                .ok_or(SlabMapError::CorruptPageTable)?;
            let pte_table_off = self
                .decode_child_offset(pd0_hi)
                .ok_or(SlabMapError::CorruptPageTable)?;
            wr64(self.pt_buf, pte_table_off + idx.pte_4k * 8, 0);
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AuthorizedSlabs {
        pub primary: Option<u16>,
        pub secondary: Option<u16>,
    }

    /// Enforce per-PD slab ownership, private channel VA exclusion, and R/W flags for
    /// compute, Ozaki stage, and DMA copy PDX submissions.
    pub fn authorize_compute_submission(
        mapper: &GpuVaMapper<'_>,
        caller_pd: u32,
        req: &n::GpuComputeReq,
    ) -> Result<AuthorizedSlabs, u8> {
        match req.op {
            n::GpuComputeOp::FlushBatch | n::GpuComputeOp::PollFence => {
                Ok(AuthorizedSlabs { primary: None, secondary: None })
            }
            n::GpuComputeOp::OzakiStage => {
                if caller_pd == 0 {
                    return Err(n::GPU_REPLY_ERR_SLAB_PERMISSION);
                }
                let qmd_span = (req.len_or_count as u64) * (n::GPU_QMD_SIZE as u64);
                if is_private_channel_va(req.src_va_or_seq, qmd_span) {
                    return Err(n::GPU_REPLY_ERR_BAD_VA);
                }
                let primary = mapper
                    .authorize_range(caller_pd, req.src_va_or_seq, qmd_span, n::GPU_SLAB_FLAG_READ)
                    .map_err(SlabMapError::to_reply_err)?;
                let secondary = if req.dst_va != 0 {
                    if is_private_channel_va(req.dst_va, 8) {
                        return Err(n::GPU_REPLY_ERR_BAD_VA);
                    }
                    Some(
                        mapper
                            .authorize_range(caller_pd, req.dst_va, 8, 0)
                            .map_err(SlabMapError::to_reply_err)?,
                    )
                } else {
                    None
                };
                Ok(AuthorizedSlabs { primary: Some(primary), secondary })
            }
            n::GpuComputeOp::SubmitComputeChain => {
                if caller_pd == 0 {
                    return Err(n::GPU_REPLY_ERR_SLAB_PERMISSION);
                }
                let qmd_span = (req.len_or_count as u64) * (n::GPU_QMD_SIZE as u64);
                if req.src_va_or_seq == 0 || is_private_channel_va(req.src_va_or_seq, qmd_span) {
                    return Err(n::GPU_REPLY_ERR_BAD_VA);
                }
                let need_slab = (req.flags & n::GPU_REQ_FLAG_SYS_DMA_SLAB) != 0;
                let primary = if need_slab || is_dynamic_slab_va(req.src_va_or_seq, qmd_span) {
                    Some(
                        mapper
                            .authorize_range(caller_pd, req.src_va_or_seq, qmd_span, n::GPU_SLAB_FLAG_READ)
                            .map_err(SlabMapError::to_reply_err)?,
                    )
                } else {
                    None
                };
                let secondary = if req.dst_va != 0 {
                    if is_private_channel_va(req.dst_va, 8) {
                        return Err(n::GPU_REPLY_ERR_BAD_VA);
                    }
                    if need_slab || is_dynamic_slab_va(req.dst_va, 8) {
                        Some(
                            mapper
                                .authorize_range(caller_pd, req.dst_va, 8, 0)
                                .map_err(SlabMapError::to_reply_err)?,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                Ok(AuthorizedSlabs { primary, secondary })
            }
            n::GpuComputeOp::DmaCopy => {
                if caller_pd == 0 {
                    return Err(n::GPU_REPLY_ERR_SLAB_PERMISSION);
                }
                let len = req.len_or_count as u64;
                if req.src_va_or_seq == 0
                    || req.dst_va == 0
                    || is_private_channel_va(req.src_va_or_seq, len)
                    || is_private_channel_va(req.dst_va, len)
                {
                    return Err(n::GPU_REPLY_ERR_BAD_VA);
                }
                let primary = if is_dynamic_slab_va(req.src_va_or_seq, len) {
                    Some(
                        mapper
                            .authorize_range(caller_pd, req.src_va_or_seq, len, n::GPU_SLAB_FLAG_READ)
                            .map_err(SlabMapError::to_reply_err)?,
                    )
                } else {
                    None
                };
                let secondary = if is_dynamic_slab_va(req.dst_va, len) {
                    Some(
                        mapper
                            .authorize_range(caller_pd, req.dst_va, len, n::GPU_SLAB_FLAG_WRITE)
                            .map_err(SlabMapError::to_reply_err)?,
                    )
                } else {
                    None
                };
                if (req.flags & n::GPU_REQ_FLAG_SYS_DMA_SLAB) != 0
                    && primary.is_none()
                    && secondary.is_none()
                {
                    return Err(n::GPU_REPLY_ERR_SLAB_NOT_FOUND);
                }
                Ok(AuthorizedSlabs { primary, secondary })
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use sex_gpu_nv::gmmu::PageTableArena;

        #[repr(align(4096))]
        struct AlignedPt<const BYTES: usize>([u8; BYTES]);

        impl<const BYTES: usize> AlignedPt<BYTES> {
            fn zeroed() -> Self {
                Self([0u8; BYTES])
            }
        }

        fn make_mapper<const BYTES: usize>(
            backing: &mut AlignedPt<BYTES>,
        ) -> GpuVaMapper<'_> {
            let pt_bus = 0x1000_0000u64;
            let used = {
                let arena = PageTableArena::init(
                    &mut backing.0,
                    pt_bus,
                    PdeAperture::SysmemCoherent,
                    PointerPolicy::UvmVolatile,
                )
                .unwrap();
                arena.used_pages()
            };
            GpuVaMapper::new(
                &mut backing.0,
                pt_bus,
                used,
                n::GPU_DYNAMIC_SLAB_VA_BASE,
                n::GPU_DYNAMIC_SLAB_VA_LIMIT,
            )
            .unwrap()
        }

        #[test]
        fn map_unmap_clears_ptes_reuses_va_and_prevents_aba() {
            let mut pt = AlignedPt::<{ 32 * PAGE_SIZE_4K }>::zeroed();
            let mut mapper = make_mapper(&mut pt);

            let bus_a = 0x0000_0002_0000_0000u64;
            let (id1, gen1, va1) = mapper
                .map_slab(
                    70,
                    bus_a,
                    3 * PAGE_SIZE_4K as u32,
                    n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE | n::GPU_SLAB_FLAG_VOLATILE,
                )
                .unwrap();
            assert_eq!(id1, 0);
            assert_eq!(gen1, 1);
            assert_eq!(va1, n::GPU_DYNAMIC_SLAB_VA_BASE);
            assert_eq!(mapper.active_count(), 1);
            assert_eq!(mapper.pd3_bus_addr(), 0x1000_0000);
            assert_eq!(mapper.capacity_pt_pages(), 32);

            for page in 0..3u64 {
                let w = mapper.walk(va1 + page * 4096 + 0x123).unwrap();
                assert_eq!(w.phys_addr, bus_a + page * 4096 + 0x123);
                assert_eq!(w.aperture, PteAperture::SysmemCoherent);
                assert_eq!(w.page_size, PageSize::Small4K);
                assert!(w.volatile);
            }

            // Record page table pages allocated (PD3 + PD2 + PD1 + PD0 + PTE = 5).
            let pt_used_after_first = mapper.used_pt_pages();
            assert_eq!(pt_used_after_first, 5);

            // Different PD cannot unmap PD 70's slab.
            assert_eq!(
                mapper.unmap_slab(71, id1, gen1, 0),
                Err(SlabMapError::PermissionDenied)
            );
            // Wrong generation cannot unmap PD 70's slab.
            assert_eq!(
                mapper.unmap_slab(70, id1, gen1 + 1, 0),
                Err(SlabMapError::NotFound)
            );
            // Overlapping bus range rejected across PDs.
            assert_eq!(
                mapper.map_slab(71, bus_a + 4096, 4096, n::GPU_SLAB_FLAG_READ),
                Err(SlabMapError::OverlappingBusRange)
            );

            // Unmap by owner with exact generation zeroes leaf PTEs and frees VA slot.
            mapper.unmap_slab(70, id1, gen1, 0).unwrap();
            assert_eq!(mapper.active_count(), 0);
            for page in 0..3u64 {
                assert!(mapper.walk(va1 + page * 4096).is_none());
            }

            // Stale unmap with old generation fails (ABA protection).
            assert_eq!(
                mapper.unmap_slab(70, id1, gen1, 0),
                Err(SlabMapError::NotFound)
            );

            // Re-mapping a new slab reuses slot 0 & VA range with bumped generation=2 and 0 extra PT pages!
            let bus_b = 0x0000_0003_0000_0000u64;
            let (id2, gen2, va2) = mapper
                .map_slab(71, bus_b, 2 * PAGE_SIZE_4K as u32, n::GPU_SLAB_FLAG_READ)
                .unwrap();
            assert_eq!(id2, 0);
            assert_eq!(gen2, 2);
            assert_eq!(va2, va1);
            assert_eq!(mapper.used_pt_pages(), pt_used_after_first);
            assert_eq!(mapper.walk(va2).unwrap().phys_addr, bus_b);
            assert!(mapper.walk(va2 + 2 * 4096).is_none());

            // Old generation from PD 70 still fails against PD 71's active slot!
            assert_eq!(
                mapper.unmap_slab(70, id2, gen1, 0),
                Err(SlabMapError::PermissionDenied)
            );
        }

        #[test]
        fn multi_2mib_boundary_and_atomic_oom_preflight() {
            // 8 PT pages: PD3(1) + PD2(1) + PD1(1) + PD0(1) + 2 PTE tables = 6 pages for 2MiB+4KiB.
            let mut pt = AlignedPt::<{ 8 * PAGE_SIZE_4K }>::zeroed();
            let mut mapper = make_mapper(&mut pt);

            let bus_big = 0x0000_0004_0000_0000u64;
            let big_len = (2 * 1024 * 1024 + 4096) as u32;
            let (id, gen, va) = mapper
                .map_slab(80, bus_big, big_len, n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE)
                .unwrap();
            assert_eq!(mapper.used_pt_pages(), 6);
            assert_eq!(mapper.walk(va).unwrap().phys_addr, bus_big);
            assert_eq!(
                mapper.walk(va + 2 * 1024 * 1024).unwrap().phys_addr,
                bus_big + 2 * 1024 * 1024
            );

            // Next slab (6 MiB) spans PD0[1] (existing) + PD0[2], PD0[3], PD0[4] (3 new PTE pages)
            // while only 2 PT pages remain (6/8) -> must fail atomically with 0 PT growth!
            let used_before = mapper.used_pt_pages();
            assert_eq!(
                mapper.map_slab(80, 0x0000_0005_0000_0000, 6 * 1024 * 1024, n::GPU_SLAB_FLAG_READ),
                Err(SlabMapError::PageTableOom)
            );
            assert_eq!(mapper.used_pt_pages(), used_before);
            assert_eq!(mapper.active_count(), 1);

            // Fence-busy protection before unmap.
            mapper.note_fence(id, 42);
            assert_eq!(mapper.unmap_slab(80, id, gen, 41), Err(SlabMapError::SlabBusy));
            mapper.unmap_slab(80, id, gen, 42).unwrap();
        }

        #[test]
        fn authorize_compute_submission_enforces_pd_rw_and_private_va_isolation() {
            let mut pt = AlignedPt::<{ 16 * PAGE_SIZE_4K }>::zeroed();
            let mut mapper = make_mapper(&mut pt);

            let (_id_ro, _g1, va_ro) = mapper
                .map_slab(10, 0x1_0000_0000, 8192, n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_VOLATILE)
                .unwrap();
            let (_id_rw, _g2, va_rw) = mapper
                .map_slab(
                    10,
                    0x1_0001_0000,
                    8192,
                    n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE | n::GPU_SLAB_FLAG_VOLATILE,
                )
                .unwrap();
            let (_id_other, _g3, va_other) = mapper
                .map_slab(
                    11,
                    0x1_0002_0000,
                    8192,
                    n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE,
                )
                .unwrap();

            // Valid OzakiStage by PD 10 referencing its own mapped slabs.
            let oz = n::GpuComputeReq::ozaki_stage(va_ro, va_rw, 4, n::GPU_REQ_FLAG_SYS_DMA_SLAB, 0);
            assert!(authorize_compute_submission(&mapper, 10, &oz).is_ok());

            // PD 11 cannot use PD 10's QMD slab.
            assert_eq!(
                authorize_compute_submission(&mapper, 11, &oz),
                Err(n::GPU_REPLY_ERR_SLAB_PERMISSION)
            );
            // PD 10 cannot pass PD 11's io_slab.
            let oz_cross = n::GpuComputeReq::ozaki_stage(va_ro, va_other, 1, 0, 0);
            assert_eq!(
                authorize_compute_submission(&mapper, 10, &oz_cross),
                Err(n::GPU_REPLY_ERR_SLAB_PERMISSION)
            );
            // QMD span exceeding slab length fails closed.
            let oz_oob = n::GpuComputeReq::ozaki_stage(va_ro + 8192 - 256, 0, 2, 0, 0);
            assert_eq!(
                authorize_compute_submission(&mapper, 10, &oz_oob),
                Err(n::GPU_REPLY_ERR_SLAB_NOT_FOUND)
            );

            // DmaCopy: va_ro -> va_rw allowed for PD 10; va_rw -> va_ro fails (dst lacks WRITE).
            let dma_ok = n::GpuComputeReq::dma_copy(va_ro, va_rw, 4096, n::GPU_REQ_FLAG_SYS_DMA_SLAB);
            assert!(authorize_compute_submission(&mapper, 10, &dma_ok).is_ok());
            let dma_ro_dst = n::GpuComputeReq::dma_copy(va_rw, va_ro, 4096, n::GPU_REQ_FLAG_SYS_DMA_SLAB);
            assert_eq!(
                authorize_compute_submission(&mapper, 10, &dma_ro_dst),
                Err(n::GPU_REPLY_ERR_SLAB_PERMISSION)
            );

            // Private channel control range (0x10_0000_0000..0x20_0000_0000) must always be rejected.
            let priv_dma = n::GpuComputeReq::dma_copy(VA_CHANNEL_PRIVATE_BASE, va_rw, 4096, 0);
            assert_eq!(
                authorize_compute_submission(&mapper, 10, &priv_dma),
                Err(n::GPU_REPLY_ERR_BAD_VA)
            );
            let priv_qmd = n::GpuComputeReq::submit_compute(n::GPU_SM86_CODE_VA, 1, 0, 0);
            assert_eq!(
                authorize_compute_submission(&mapper, 10, &priv_qmd),
                Err(n::GPU_REPLY_ERR_BAD_VA)
            );
        }

        #[test]
        fn arena_handoff_preserves_sm86_code_and_grctx_alongside_dynamic_slabs() {
            let mut pt = AlignedPt::<{ 32 * PAGE_SIZE_4K }>::zeroed();
            let pt_bus = 0x2000_0000u64;
            let code_bus = 0x8000_0000u64;
            let used = {
                let mut arena = PageTableArena::init(
                    &mut pt.0,
                    pt_bus,
                    PdeAperture::SysmemCoherent,
                    PointerPolicy::UvmVolatile,
                )
                .unwrap();
                for i in 0..(n::GPU_SM86_CODE_BYTES / PAGE_SIZE_4K) {
                    let off = (i * PAGE_SIZE_4K) as u64;
                    arena
                        .map_4k(
                            n::GPU_SM86_CODE_VA + off,
                            code_bus + off,
                            PteAperture::SysmemCoherent,
                            true,
                        )
                        .unwrap();
                }
                arena.used_pages()
            };
            let mut mapper = GpuVaMapper::new(
                &mut pt.0,
                pt_bus,
                used,
                n::GPU_DYNAMIC_SLAB_VA_BASE,
                n::GPU_DYNAMIC_SLAB_VA_LIMIT,
            )
            .unwrap();

            // Static GR context mapping via map_static_4k_page + dynamic slab map/unmap.
            mapper.map_static_4k_page(0x0000_0018_0000_0000, 0x9000_0000).unwrap();
            let (id, gen, dyn_va) = mapper
                .map_slab(55, 0xa000_0000, 8192, n::GPU_SLAB_FLAG_READ | n::GPU_SLAB_FLAG_WRITE)
                .unwrap();
            assert_eq!(mapper.walk(n::GPU_SM86_CODE_VA).unwrap().phys_addr, code_bus);
            assert_eq!(
                mapper.walk(n::GPU_SM86_CODE_VA + 0xf000).unwrap().phys_addr,
                code_bus + 0xf000
            );
            assert_eq!(mapper.walk(0x0000_0018_0000_0000).unwrap().phys_addr, 0x9000_0000);
            assert_eq!(mapper.walk(dyn_va).unwrap().phys_addr, 0xa000_0000);

            mapper.unmap_slab(55, id, gen, 0).unwrap();
            assert!(mapper.walk(dyn_va).is_none());
            // Static pages remain intact after dynamic unmap.
            assert_eq!(mapper.walk(n::GPU_SM86_CODE_VA).unwrap().phys_addr, code_bus);
            assert_eq!(mapper.walk(0x0000_0018_0000_0000).unwrap().phys_addr, 0x9000_0000);
        }
    }
}

struct ComputeRuntime {
    ring: ComputeSubmitRing<'static>,
    mapper: va_mapper::GpuVaMapper<'static>,
    session: Session<'static, 'static>,
    handles: ComputeChannelHandles,
    bar0: Bar0,
    token: u32,
    _sm86_code_cpu: &'static mut [u8],
}

/// Persistent GSP-RM memory backing `ComputeRuntime.session`.
static mut GSP_MEMORY: Option<Memory<'static>> = None;

/// Persistent Stage N4d+ compute + DMA submission ring and dynamic GMMU mapper (initialized once N4d succeeds).
static mut COMPUTE_RUNTIME: Option<ComputeRuntime> = None;

fn map_gpu_req_error(err: n::GpuComputeError) -> u8 {
    match err {
        n::GpuComputeError::UnalignedAddress => n::GPU_REPLY_ERR_BAD_ALIGNMENT,
        n::GpuComputeError::GpuVaOutOfBounds => n::GPU_REPLY_ERR_BAD_VA,
        n::GpuComputeError::InvalidLength => n::GPU_REPLY_ERR_BAD_LENGTH,
        n::GpuComputeError::UnsupportedOpcode => n::GPU_REPLY_ERR_UNSUPPORTED,
        _ => n::GPU_REPLY_ERR_INVALID_REQ,
    }
}

fn map_ring_error(err: RingError) -> u8 {
    match err {
        RingError::InvalidAlignment => n::GPU_REPLY_ERR_BAD_ALIGNMENT,
        RingError::InvalidGpuVa => n::GPU_REPLY_ERR_BAD_VA,
        RingError::InvalidLength => n::GPU_REPLY_ERR_BAD_LENGTH,
        RingError::RingFull => n::GPU_REPLY_ERR_RING_FULL,
        RingError::InvalidQmd | RingError::PushBuf(_) => n::GPU_REPLY_ERR_INVALID_QMD,
        RingError::BufferTooSmall => n::GPU_REPLY_ERR_INVALID_REQ,
    }
}

fn note_authorized_slabs(mapper: &mut va_mapper::GpuVaMapper<'_>, auth: va_mapper::AuthorizedSlabs, seq: u64) {
    if let Some(id) = auth.primary {
        mapper.note_fence(id, seq);
    }
    if let Some(id) = auth.secondary {
        mapper.note_fence(id, seq);
    }
}

fn handle_slab_pdx(m: &sex_pdx::PdxMessage) -> Option<u64> {
    if n::GpuSlabOp::from_opcode(m.type_id).is_none() {
        return None;
    }
    let req = match n::GpuSlabMapReq::decode_pdx(m.type_id, [m.arg0, m.arg1, m.arg2]) {
        Ok(r) => r,
        Err(e) => return Some(n::GpuSlabReply::err(map_gpu_req_error(e)).to_pdx_word()),
    };
    let rt = unsafe { (*core::ptr::addr_of_mut!(COMPUTE_RUNTIME)).as_mut() };
    let Some(rt) = rt else {
        return Some(n::GpuSlabReply::err(n::GPU_REPLY_ERR_NOT_READY).to_pdx_word());
    };

    let reply = match req.op {
        n::GpuSlabOp::Map => {
            match rt.mapper.map_slab(m.caller_pd, req.bus_addr, req.len_bytes, req.flags) {
                Ok((slab_id, generation, gpu_va)) => {
                    if (req.flags & n::GPU_SLAB_FLAG_VA_40BIT) != 0
                        && gpu_va + (req.len_bytes as u64) - 1 > n::GPU_VA_MAX_40BIT
                    {
                        let _ = rt.mapper.unmap_slab(m.caller_pd, slab_id, generation, rt.ring.completed_seq());
                        n::GpuSlabReply::err(n::GPU_REPLY_ERR_BAD_VA)
                    } else {
                        fence(Ordering::SeqCst);
                        if compute_rm::bar0_invalidate_tlb(&mut rt.bar0, &mut Tsc, rt.mapper.pd3_bus_addr()).is_err() {
                            let _ = rt.mapper.unmap_slab(m.caller_pd, slab_id, generation, rt.ring.completed_seq());
                            n::GpuSlabReply::err(n::GPU_REPLY_ERR_NOT_READY)
                        } else {
                            let _ = rt.session.invalidate_tlb(
                                &mut rt.bar0,
                                &mut Tsc,
                                rt.handles.client,
                                rt.handles.subdevice,
                                &InvalidateTlbParams::new(rt.handles.client, rt.handles.device, rt.handles.vaspace),
                            );
                            n::GpuSlabReply::mapped(slab_id, generation, gpu_va)
                        }
                    }
                }
                Err(e) => n::GpuSlabReply::err(e.to_reply_err()),
            }
        }
        n::GpuSlabOp::Unmap => {
            match rt.mapper.check_unmap_ready(m.caller_pd, req.slab_id, req.generation) {
                Ok(wait_seq) => {
                    if wait_seq > rt.ring.completed_seq() {
                        if rt.ring.pending_count() > 0 && wait_seq <= rt.ring.last_enqueued_seq() {
                            let _ = rt.ring.flush_batch(&mut rt.bar0, rt.token);
                        }
                        for _ in 0..UNMAP_FENCE_POLLS {
                            if rt.ring.completed_seq() >= wait_seq {
                                break;
                            }
                            Tsc.delay_us(10);
                        }
                        let _ = rt.ring.reclaim_completed();
                    }
                    match rt.mapper.unmap_slab(m.caller_pd, req.slab_id, req.generation, rt.ring.completed_seq()) {
                        Ok(()) => {
                            fence(Ordering::SeqCst);
                            let _ = compute_rm::bar0_invalidate_tlb(&mut rt.bar0, &mut Tsc, rt.mapper.pd3_bus_addr());
                            let _ = rt.session.invalidate_tlb(
                                &mut rt.bar0,
                                &mut Tsc,
                                rt.handles.client,
                                rt.handles.subdevice,
                                &InvalidateTlbParams::new(rt.handles.client, rt.handles.device, rt.handles.vaspace),
                            );
                            n::GpuSlabReply::unmapped(req.slab_id, req.generation)
                        }
                        Err(e) => n::GpuSlabReply::err(e.to_reply_err()),
                    }
                }
                Err(e) => n::GpuSlabReply::err(e.to_reply_err()),
            }
        }
    };
    Some(reply.to_pdx_word())
}

fn handle_compute_pdx(m: &sex_pdx::PdxMessage) -> Option<u64> {
    if let Some(reply) = handle_slab_pdx(m) {
        return Some(reply);
    }
    if n::GpuComputeOp::from_opcode(m.type_id).is_none() {
        return None;
    }
    let req = match n::GpuComputeReq::decode_pdx(m.type_id, [m.arg0, m.arg1, m.arg2]) {
        Ok(r) => r,
        Err(e) => return Some(n::GpuFenceReply::err(map_gpu_req_error(e)).to_pdx_word()),
    };
    let rt = unsafe { (*core::ptr::addr_of_mut!(COMPUTE_RUNTIME)).as_mut() };
    let Some(rt) = rt else {
        return Some(n::GpuFenceReply::err(n::GPU_REPLY_ERR_NOT_READY).to_pdx_word());
    };

    let auth = match va_mapper::authorize_compute_submission(&rt.mapper, m.caller_pd, &req) {
        Ok(a) => a,
        Err(code) => return Some(n::GpuFenceReply::err(code).to_pdx_word()),
    };

    let flush_requested = (req.flags & n::GPU_REQ_FLAG_FLUSH) != 0;
    let reply = match req.op {
        n::GpuComputeOp::SubmitComputeChain | n::GpuComputeOp::OzakiStage => {
            // Do not dereference caller CPU pointers across PDs; submit the validated
            // GPU-mapped QMD VA (`256`-byte aligned, `< 1 TiB`) through GMMU/IOMMU isolation.
            match rt.ring.enqueue_external_qmd(req.src_va_or_seq, m.caller_pd) {
                Ok(seq) => {
                    note_authorized_slabs(&mut rt.mapper, auth, seq);
                    if flush_requested {
                        if let Err(e) = rt.ring.flush_batch(&mut rt.bar0, rt.token) {
                            n::GpuFenceReply::err(map_ring_error(e))
                        } else {
                            n::GpuFenceReply::ok(seq, rt.ring.poll_fence(seq))
                        }
                    } else {
                        n::GpuFenceReply::ok(seq, false)
                    }
                }
                Err(e) => n::GpuFenceReply::err(map_ring_error(e)),
            }
        }
        n::GpuComputeOp::DmaCopy => {
            match rt.ring.enqueue_dma_copy(
                req.src_va_or_seq,
                req.dst_va,
                req.len_or_count,
                m.caller_pd,
            ) {
                Ok(seq) => {
                    note_authorized_slabs(&mut rt.mapper, auth, seq);
                    if flush_requested {
                        if let Err(e) = rt.ring.flush_batch(&mut rt.bar0, rt.token) {
                            n::GpuFenceReply::err(map_ring_error(e))
                        } else {
                            n::GpuFenceReply::ok(seq, rt.ring.poll_fence(seq))
                        }
                    } else {
                        n::GpuFenceReply::ok(seq, false)
                    }
                }
                Err(e) => n::GpuFenceReply::err(map_ring_error(e)),
            }
        }
        n::GpuComputeOp::FlushBatch => {
            if let Err(e) = rt.ring.flush_batch(&mut rt.bar0, rt.token) {
                n::GpuFenceReply::err(map_ring_error(e))
            } else {
                let latest = rt.ring.last_enqueued_seq();
                n::GpuFenceReply::ok(latest, rt.ring.poll_fence(latest))
            }
        }
        n::GpuComputeOp::PollFence => {
            let mut completed = rt.ring.completed_seq();
            if rt.ring.pending_count() > 0
                && req.src_va_or_seq > completed
                && req.src_va_or_seq <= rt.ring.last_enqueued_seq()
            {
                let _ = rt.ring.flush_batch(&mut rt.bar0, rt.token);
                completed = rt.ring.completed_seq();
            }
            let _ = rt.ring.reclaim_completed();
            n::GpuFenceReply::ok(completed, completed >= req.src_va_or_seq)
        }
    };
    Some(reply.to_pdx_word())
}

fn flush_pending_compute_ring() {
    let rt = unsafe { (*core::ptr::addr_of_mut!(COMPUTE_RUNTIME)).as_mut() };
    if let Some(rt) = rt {
        if rt.ring.pending_count() > 0 {
            let _ = rt.ring.flush_batch(&mut rt.bar0, rt.token);
        }
        let _ = rt.ring.reclaim_completed();
    }
}

fn handle_swapchain_pdx(m: &sex_pdx::PdxMessage) -> Option<u64> {
    match m.type_id {
        OP_SWAPCHAIN_QUERY_CAPS | OP_SWAPCHAIN_REGISTER_IMAGE | OP_SWAPCHAIN_PRESENT => {
            let state = unsafe { &mut *core::ptr::addr_of_mut!(SWAPCHAIN_STATE) };
            match state.dispatch_pdx(m.type_id, [m.arg0, m.arg1, m.arg2]) {
                Ok(_) => Some(0),
                Err(_) => Some(u64::MAX),
            }
        }
        _ => None,
    }
}

/// Service loop: only messages wake us; handles `OP_GPU_*` compute/DMA ring IPC
/// and `OP_SWAPCHAIN_*` PDX hooks, replying `u64::MAX` for unknown opcodes.
fn park() -> ! {
    loop {
        while let Some(m) = sex_pdx::pdx_try_listen_raw(0) {
            if m.type_id <= 1 { continue; }
            let reply = handle_compute_pdx(&m)
                .or_else(|| handle_swapchain_pdx(&m))
                .unwrap_or(u64::MAX);
            let _ = sex_pdx::pdx_reply(m.caller_pd, reply);
        }
        flush_pending_compute_ring();
        sex_pdx::sys_wait_self();
    }
}

// ── Time: the TSC, measured against the kernel's millisecond tick ───────────

static TSC_PER_US: AtomicU64 = AtomicU64::new(3000);
fn rdtsc() -> u64 { unsafe { core::arch::x86_64::_rdtsc() } }
fn calibrate() {
    let start = sex_pdx::get_ticks();
    let mut t = start;
    while t == start { core::hint::spin_loop(); t = sex_pdx::get_ticks(); }
    let (t0, c0) = (t, rdtsc());
    while sex_pdx::get_ticks() < t0 + 20 { core::hint::spin_loop(); }
    TSC_PER_US.store(((rdtsc() - c0) / 20_000).clamp(100, 10_000), Ordering::Relaxed);
}
struct Tsc;
impl Clock for Tsc {
    fn delay_us(&mut self, us: u32) {
        let end = rdtsc().saturating_add(us as u64 * TSC_PER_US.load(Ordering::Relaxed));
        while rdtsc() < end { core::hint::spin_loop(); }
    }
}

// ── Registers: the leased BAR0 view ─────────────────────────────────────────

#[derive(Clone, Copy)]
struct Bar0 { base: u64, length: u64 }
impl Mmio for Bar0 {
    fn read(&mut self, offset: u32) -> u32 {
        if offset as u64 + 4 > self.length || offset % 4 != 0 { return u32::MAX; }
        unsafe { core::ptr::read_volatile((self.base + offset as u64) as *const u32) }
    }
    fn write(&mut self, offset: u32, value: u32) {
        if offset as u64 + 4 > self.length || offset % 4 != 0 { return; }
        unsafe { core::ptr::write_volatile((self.base + offset as u64) as *mut u32, value) }
    }
}

fn region(slot: u64, rights: u8) -> Option<sex_pdx::memory_region::RegionView> {
    let info = sex_pdx::memory_region_info(slot).ok()?;
    if info.rights & rights != rights { return None; }
    sex_pdx::memory_region_full_view(slot, rights).ok().filter(|v| v.virtual_address != 0 && v.length != 0)
}

fn hex8(b: &[u8; 32]) -> u32 { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }

/// A pinned file of the pack whose bytes really hash to the pin.
fn firmware<'a>(p: &Pack<'a>, name: &str) -> Option<&'a [u8]> {
    use sha2::Digest;
    let f = match p.pinned(name) {
        Ok(f) => f,
        Err(e) => { log!("[nvidia.gsp.failed] step=firmware file={} reason={:?} hint=run_scripts/fetch_nvidia_gsp_firmware.sh_before_building", name, e); return None; }
    };
    let digest: [u8; 32] = sha2::Sha256::digest(f.data).into();
    if digest != f.sha256 {
        log!("[nvidia.gsp.failed] step=firmware file={} reason=sha256_mismatch have={:08x} want={:08x}", name, hex8(&digest), hex8(&f.sha256));
        return None;
    }
    log!("[nvidia.firmware] file={} bytes={} sha256=ok", name, f.data.len());
    Some(f.data)
}

fn step_line(s: Step, r: &Report) {
    match s {
        Step::Chip => log!("[nvidia.gsp] step=chip boot0={:#010x} chipset={:#x} vram_mib={} unloaded_wpr2={}", r.boot0, r.chipset, r.fb_size >> 20, r.unloaded_wpr2 as u8),
        Step::Vbios => log!("[nvidia.gsp] step=vbios bytes={} version={:02x}.{:02x}.{:02x}.{:02x}.{:02x}", r.vbios_len,
            r.vbios_version[0], r.vbios_version[1], r.vbios_version[2], r.vbios_version[3], r.vbios_version[4]),
        Step::Layout => log!("[nvidia.gsp] step=layout frts={:#x} wpr2={:#x}+{:#x} heap_mib={} elf={:#x}", r.layout.frts.addr,
            r.layout.wpr2.addr, r.layout.wpr2.size, r.layout.heap.size >> 20, r.layout.elf.addr),
        Step::Fwsec => log!("[nvidia.gsp] step=fwsec_frts signature={} wpr2_lo={:#x} wpr2_hi={:#x}", r.fwsec_sig, r.wpr2_lo, r.wpr2_hi),
        Step::Booter => log!("[nvidia.gsp] step=booter signature={} app_version={:#x}", r.booter_sig, r.app_version),
        Step::InitDone => log!("[nvidia.gsp] step=init_done events={} sequencer_runs={}", r.events, r.sequencer_runs),
        other => log!("[nvidia.gsp] step={}", other.name()),
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    unsafe { ALLOCATOR.lock().init(core::ptr::addr_of_mut!(HEAP) as *mut u8, HEAP_BYTES); }
    log!("[sexgpu-nv.start] firmware={}", boot::FW_VERSION);
    let Ok(id) = sex_pdx::device_identity(n::SLOT) else { log!("[sexgpu-nv.idle] gpu=none"); park() };
    let bars = n::bars(n::SLOT);
    let Some(view) = region(n::SLOT, QUERY_VIEW | READ | WRITE).filter(|v| v.dma_address.is_none() && v.length >= n::REGISTER_BYTES) else {
        log!("[nvidia.gsp.failed] step=lease reason=register_view_missing"); park()
    };
    let Ok(bars) = bars else { log!("[nvidia.gsp.failed] step=lease reason=bars_unreadable"); park() };
    log!("[nvidia.gpu] vendor={:#06x} device={:#06x} bar0={:#x} bar1={:#x} bar3={:#x} bus={:02x}:{:02x}.{} view_bytes={}",
        id.vendor, id.product, bars.bar0, bars.bar1, bars.bar3, bars.bus, bars.devfn >> 3, bars.devfn & 7, view.length);

    // Enable Memory Space decode and Bus Master BEFORE touching BAR0: firmware
    // on Optimus laptops often leaves the dGPU with Memory Decode off.
    match sex_pdx::device_command(n::SLOT, c::NIC_BITS as u64, 0) {
        Ok(r) if r.after & c::NIC_BITS == c::NIC_BITS => {}
        other => { log!("[nvidia.gsp.failed] step=command ok={}", other.is_ok() as u8); park() }
    }

    let mut bar0 = Bar0 { base: view.virtual_address, length: view.length };
    let boot0 = bar0.read(sex_gpu_nv::regs::PMC_BOOT_0);
    if boot0 == u32::MAX {
        log!("[nvidia.gsp.failed] step=chip reason=reads_all_ones hint=gpu_powered_off_or_link_down"); park()
    }
    let Some(chip) = Chip::decode(boot0).filter(|c| c.gsp_boot_supported()) else {
        log!("[nvidia.gsp.failed] step=chip reason=unsupported boot0={:#010x}", boot0); park()
    };

    // Firmware: the pack BOOT loaded, each file checked against its pin.
    let Some(pack_view) = region(n::SLOT_FIRMWARE, QUERY_VIEW | READ) else {
        log!("[nvidia.gsp.failed] step=firmware reason=no_pack module={}", n::FIRMWARE_MODULE); park()
    };
    let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(pack_view.virtual_address as *const u8, pack_view.length as usize) };
    let p = match Pack::parse(bytes) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => { log!("[nvidia.gsp.failed] step=firmware reason=pack_empty hint=run_scripts/fetch_nvidia_gsp_firmware.sh_before_building"); park() }
        Err(e) => { log!("[nvidia.gsp.failed] step=firmware reason={:?}", e); park() }
    };
    let (Some(booter_load), Some(bootloader), Some(gsp)) =
        (firmware(&p, pack::BOOTER_LOAD), firmware(&p, pack::BOOTLOADER), firmware(&p, pack::GSP_RM)) else { park() };
    let booter_unload = firmware(&p, pack::BOOTER_UNLOAD);
    let f = Firmware { booter_load, booter_unload, bootloader, gsp };
    let sizes = match Sizes::for_firmware(&chip, &f) {
        Ok(s) => s,
        Err(e) => { log!("[nvidia.gsp.failed] step=firmware reason={:?}", e); park() }
    };

    // Memory: the DMA pool, cut into the boot's buffers; the remainder backs stage N4d compute.
    let pool = region(n::SLOT_DMA, QUERY_VIEW | READ | WRITE | DMA_ADDRESS)
        .filter(|v| v.length == n::DMA_BYTES).and_then(|v| v.dma_address.map(|bus| (v, bus)));
    let Some((pool, bus)) = pool else { log!("[nvidia.gsp.failed] step=dma reason=no_pool"); park() };
    let pool_bytes: &'static mut [u8] = unsafe { core::slice::from_raw_parts_mut(pool.virtual_address as *mut u8, pool.length as usize) };
    let boot_need = (sizes.total() + PAGE_SIZE_4K - 1) & !(PAGE_SIZE_4K - 1);
    if pool_bytes.len() < boot_need {
        log!("[nvidia.gsp.failed] step=dma reason=BufferTooSmall pool={} need={}", pool.length, boot_need); park()
    }
    let (boot_pool, compute_pool) = pool_bytes.split_at_mut(boot_need);
    let compute_bus = bus + boot_need as u64;
    let scratch: &'static mut [u8] = unsafe { &mut *core::ptr::addr_of_mut!(SCRATCH) };
    let mut mem = match Memory::carve(boot_pool, bus, &sizes, scratch) {
        Ok(m) => m,
        Err(e) => { log!("[nvidia.gsp.failed] step=dma reason={:?} pool={} need={}", e, pool.length, sizes.total()); park() }
    };
    log!("[nvidia.dma] pool_bytes={} need={} compute_avail={} bus={:#x}", pool.length, sizes.total(), compute_pool.len(), bus);

    calibrate();
    let cfg = Config {
        system: SystemInfo { bar0: bars.bar0, bar1: bars.bar1, bar_inst: bars.bar3, bus: bars.bus, devfn: bars.devfn, max_user_va: MAX_USER_VA },
        init_polls: INIT_POLLS,
    };
    let vbios: &'static mut [u8] = unsafe { &mut *core::ptr::addr_of_mut!(VBIOS) };
    let started = sex_pdx::get_ticks();
    let report = match boot::boot(&mut bar0, &mut Tsc, &cfg, &f, vbios, &mut mem, &mut |s: Step, r: &Report| step_line(s, r)) {
        Ok(r) => {
            log!("[nvidia.gsp.ready] chipset={:#x} vram_mib={} wpr2_lo={:#x} wpr2_hi={:#x} events={} ms={}", r.chipset, r.fb_size >> 20,
                r.wpr2_lo, r.wpr2_hi, r.events, sex_pdx::get_ticks() - started);
            r
        }
        Err(e) => { log!("[nvidia.gsp.failed] step={} reason={:?} ms={}", e.step.name(), e.error, sex_pdx::get_ticks() - started); park() }
    };
    rm_bringup(&mut bar0, mem, &report, compute_pool, compute_bus);
    park()
}

/// Stage N4c: ask GSP-RM what it found, then open our own client, device and subdevice
/// and read the display engine's shape (heads), which N5 builds on.
/// Followed by non-fatal stage N4d compute/DMA semaphore smoke bring-up.
fn rm_bringup(bar0: &mut Bar0, mem: Memory<'static>, report: &Report, compute_pool: &'static mut [u8], compute_bus: u64) {
    let mem_ref = unsafe { (*core::ptr::addr_of_mut!(GSP_MEMORY)).insert(mem) };
    let mut s = Session::new(mem_ref, report.cmdq_seq, report.app_version);
    let info = match s.static_info(bar0, &mut Tsc) {
        Ok(i) => i,
        Err(e) => { log!("[nvidia.rm.failed] step=static_info reason={:?}", e); return }
    };
    log!("[nvidia.rm] name=\"{}\" chip={} vram_mib={} usable_mib={} bus_bits={} ram_type={} l2_kib={} gpcs={} tpcs={} mobile={} vbios_valid={} subsystem={:04x}:{:04x}",
        info.name_str(), info.short_name_str(), info.fb_length >> 20, info.fb_usable >> 20, info.fb_bus_width, info.fb_ram_type,
        info.l2_cache_size >> 10, info.gpcs, info.tpcs, info.mobile as u8, info.vbios_valid as u8, info.vbios_sub_vendor, info.vbios_sub_device);
    if let Err(e) = s.open_device(bar0, &mut Tsc) {
        log!("[nvidia.rm.failed] step=device reason={:?}", e); return
    }
    log!("[nvidia.rm.device] client={:#x} device={:#x} subdevice={:#x}", rm::CLIENT, rm::DEVICE, rm::SUBDEVICE);
    match s.display_static_info(bar0, &mut Tsc, &info) {
        Ok(d) => log!("[nvidia.rm.display] heads={} windows={:#x} primary_vga={} internal_active={:#x} i2c_port={}",
            d.heads, d.window_mask, d.primary_vga as u8, d.internal_active_mask, d.i2c_port),
        Err(e) => log!("[nvidia.rm.failed] step=display reason={:?}", e),
    }
    log!("[nvidia.rm.ready] other_events={}", s.other_events);
    bring_up_compute_smoke(bar0, s, &info, compute_pool, compute_bus);
}

// ── Stage N4d: Ampere compute + GRCE DMA semaphore smoke bring-up ───────────

struct DmaBump<'a> {
    rest: &'a mut [u8],
    bus: u64,
}

impl<'a> DmaBump<'a> {
    fn new(buf: &'a mut [u8], bus: u64) -> Self { Self { rest: buf, bus } }

    fn alloc_zeroed(&mut self, bytes: usize) -> Option<(&'a mut [u8], u64)> {
        let n = (bytes + PAGE_SIZE_4K - 1) & !(PAGE_SIZE_4K - 1);
        if n == 0 || n > self.rest.len() { return None; }
        let (head, tail) = core::mem::take(&mut self.rest).split_at_mut(n);
        self.rest = tail;
        head.fill(0);
        let addr = self.bus;
        self.bus += n as u64;
        Some((head, addr))
    }
}

fn map_4k_range(arena: &mut PageTableArena<'_>, va: u64, pa: u64, bytes: usize) -> Result<(), sex_gpu_nv::Error> {
    let pages = (bytes + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
    for i in 0..pages {
        let off = (i * PAGE_SIZE_4K) as u64;
        arena.map_4k(va + off, pa + off, PteAperture::SysmemCoherent, true)?;
    }
    Ok(())
}

/// Non-fatal stage N4d smoke test: brings up an externally-owned GMMU v2 VA space,
/// Ampere compute (`0xC7C0`) + GRCE (`0xC7B5`) channel, promotes GR context buffers,
/// submits subchannel init + a 64-bit host semaphore release, rings the BAR0 doorbell,
/// and verifies the GPU writes back the expected coherent semaphore value.
fn bring_up_compute_smoke(
    bar0: &mut Bar0,
    mut s: Session<'static, 'static>,
    info: &StaticInfo,
    compute_pool: &'static mut [u8],
    compute_bus: u64,
) {
    const PT_ARENA_BYTES: usize = 1024 * 1024;
    const GPFIFO_ENTRIES: u32 = 4096;
    const GPFIFO_BYTES: usize = (GPFIFO_ENTRIES as usize) * 8;
    const MTHDBUF_CAP: usize = 64 * 1024;
    const PB_AND_SEM_BYTES: usize = 64 * 1024;
    const SEM_OFFSET: usize = 0x8000;
    const LMEM_BYTES: usize = 64 * 1024;
    const RING_PB_BYTES: usize = 128 * 1024;
    const RING_QMD_BYTES: usize = 64 * 1024;
    const RING_SEM_BYTES: usize = PAGE_SIZE_4K;
    const SM86_CODE_BYTES: usize = n::GPU_SM86_CODE_BYTES;
    const VA_GPFIFO: u64 = 0x0000_0010_0000_0000;
    const VA_PB: u64 = 0x0000_0010_0002_0000;
    const VA_LMEM: u64 = 0x0000_0010_0005_0000;
    const VA_RING_PB: u64 = 0x0000_0010_0010_0000;
    const VA_RING_QMD: u64 = 0x0000_0010_0020_0000;
    const VA_RING_SEM: u64 = 0x0000_0010_0030_0000;
    const VA_SM86_CODE: u64 = n::GPU_SM86_CODE_VA;
    const VA_GRCTX_BASE: u64 = 0x0000_0018_0000_0000;
    const GRCTX_VA_STRIDE: u64 = 0x0100_0000; // 16 MiB
    const GPU_LMEM_WINDOW: u64 = 0x0000_7293_0000_0000;
    const GPU_SHMEM_WINDOW: u64 = 0x0000_7294_0000_0000;
    const SMOKE_SEQ: u64 = 0x5345_5830_0000_0001;
    const SEM_POLLS: u32 = 200_000; // x 10 us = 2 s

    let mut dma = DmaBump::new(compute_pool, compute_bus);
    let Some((pt_cpu, pt_bus)) = dma.alloc_zeroed(PT_ARENA_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=pt_arena_oom"); return
    };
    let Some((gpfifo_cpu, gpfifo_bus)) = dma.alloc_zeroed(GPFIFO_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=gpfifo_oom"); return
    };
    let Some((userd_cpu, userd_bus)) = dma.alloc_zeroed(PAGE_SIZE_4K) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=userd_oom"); return
    };
    let Some((_inst_cpu, inst_bus)) = dma.alloc_zeroed(PAGE_SIZE_4K) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=inst_oom"); return
    };
    let Some((_mthdbuf_cpu, mthdbuf_bus)) = dma.alloc_zeroed(MTHDBUF_CAP) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=mthdbuf_oom"); return
    };
    let Some((pb_cpu, pb_bus)) = dma.alloc_zeroed(PB_AND_SEM_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=pushbuf_oom"); return
    };
    let Some((_lmem_cpu, lmem_bus)) = dma.alloc_zeroed(LMEM_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=lmem_oom"); return
    };
    let Some((ring_pb_cpu, ring_pb_bus)) = dma.alloc_zeroed(RING_PB_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=ring_pb_oom"); return
    };
    let Some((ring_qmd_cpu, ring_qmd_bus)) = dma.alloc_zeroed(RING_QMD_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=ring_qmd_oom"); return
    };
    let Some((ring_sem_cpu, ring_sem_bus)) = dma.alloc_zeroed(RING_SEM_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=ring_sem_oom"); return
    };
    let Some((sm86_code_cpu, sm86_code_bus)) = dma.alloc_zeroed(SM86_CODE_BYTES) else {
        log!("[nvidia.compute.failed] step=dma_carve reason=sm86_code_oom"); return
    };
    let sm86_staged = stage_sm86_kernels(sm86_code_cpu, VA_SM86_CODE);

    let h = ComputeChannelHandles::default_for_rm_device();
    let (pd3_bus, used_pt_pages) = {
        let mut arena = match PageTableArena::init(
            &mut *pt_cpu,
            pt_bus,
            PdeAperture::SysmemCoherent,
            PointerPolicy::UvmVolatile,
        ) {
            Ok(a) => a,
            Err(e) => { log!("[nvidia.compute.failed] step=gmmu_init reason={:?}", e); return }
        };
        if let Err(e) = map_4k_range(&mut arena, VA_GPFIFO, gpfifo_bus, GPFIFO_BYTES)
            .and_then(|()| map_4k_range(&mut arena, VA_PB, pb_bus, PB_AND_SEM_BYTES))
            .and_then(|()| map_4k_range(&mut arena, VA_LMEM, lmem_bus, LMEM_BYTES))
            .and_then(|()| map_4k_range(&mut arena, VA_RING_PB, ring_pb_bus, RING_PB_BYTES))
            .and_then(|()| map_4k_range(&mut arena, VA_RING_QMD, ring_qmd_bus, RING_QMD_BYTES))
            .and_then(|()| map_4k_range(&mut arena, VA_RING_SEM, ring_sem_bus, RING_SEM_BYTES))
            .and_then(|()| map_4k_range(&mut arena, VA_SM86_CODE, sm86_code_bus, SM86_CODE_BYTES))
        {
            log!("[nvidia.compute.failed] step=gmmu_map reason={:?}", e); return
        }

        if let Err(e) = s.alloc_vaspace(bar0, &mut Tsc, h.client, h.device, h.vaspace, &VaSpaceAllocParams::externally_owned_49bit()) {
            log!("[nvidia.compute.failed] step=vaspace reason={:?}", e); return
        }
        if let Err(e) = s.set_page_directory(bar0, &mut Tsc, &SetPageDirectoryParams::ampere_sysmem_coh(h.client, h.device, h.vaspace, arena.pd3_bus_addr())) {
            log!("[nvidia.compute.failed] step=set_page_directory reason={:?}", e); return
        }
        if let Err(e) = s.alloc_channel_group(bar0, &mut Tsc, h.client, h.device, h.chgrp, &ChannelGroupAllocParams::graphics()) {
            log!("[nvidia.compute.failed] step=channel_group reason={:?}", e); return
        }
        if let Err(e) = s.alloc_context_share(bar0, &mut Tsc, h.client, h.chgrp, h.ctxshare, &ContextShareAllocParams::sync(h.vaspace)) {
            log!("[nvidia.compute.failed] step=context_share reason={:?}", e); return
        }

        let mthdbuf_sz = match s.query_ce_method_buf_size(bar0, &mut Tsc, info.internal_client, info.internal_subdevice) {
            Ok(sz) if sz > 0 && (sz as usize) <= MTHDBUF_CAP => sz as u64,
            _ => 0x5000,
        };
        let ch_params = GpFifoAllocParams::ampere_compute(
            h.ctxshare,
            VA_GPFIFO,
            GPFIFO_ENTRIES,
            inst_bus,
            userd_bus,
            mthdbuf_bus,
            mthdbuf_sz,
        );
        if let Err(e) = s.alloc_gpfifo_channel(bar0, &mut Tsc, h.client, h.chgrp, h.channel, &ch_params) {
            log!("[nvidia.compute.failed] step=gpfifo_channel reason={:?}", e); return
        }
        if let Err(e) = s.alloc_engine_obj(bar0, &mut Tsc, h.client, h.channel, h.compute_obj, compute_rm::CLASS_AMPERE_COMPUTE_B) {
            log!("[nvidia.compute.failed] step=compute_obj reason={:?}", e); return
        }
        if let Err(e) = s.alloc_engine_obj(bar0, &mut Tsc, h.client, h.channel, h.gr3d_obj, compute_rm::CLASS_AMPERE_3D_B) {
            log!("[nvidia.compute.failed] step=gr3d_obj reason={:?}", e); return
        }
        if let Err(e) = s.alloc_engine_obj(bar0, &mut Tsc, h.client, h.channel, h.copy_obj, compute_rm::CLASS_AMPERE_DMA_COPY_A) {
            log!("[nvidia.compute.failed] step=copy_obj reason={:?}", e); return
        }

        (arena.pd3_bus_addr(), arena.used_pages())
    };
    let _ = pd3_bus;

    let token = match s.get_work_submit_token(bar0, &mut Tsc, h.client, h.channel) {
        Ok(t) => t,
        Err(e) => { log!("[nvidia.compute.failed] step=work_submit_token reason={:?}", e); return }
    };

    let gr_info = match s.query_gr_ctx_buf_info(bar0, &mut Tsc, info.internal_client, info.internal_subdevice) {
        Ok(g) => g,
        Err(e) => { log!("[nvidia.compute.failed] step=gr_ctx_buf_info reason={:?}", e); return }
    };
    let mut mapper = match va_mapper::GpuVaMapper::new(
        pt_cpu,
        pt_bus,
        used_pt_pages,
        n::GPU_DYNAMIC_SLAB_VA_BASE,
        n::GPU_DYNAMIC_SLAB_VA_LIMIT,
    ) {
        Ok(m) => m,
        Err(e) => { log!("[nvidia.compute.failed] step=va_mapper_init reason={:?}", e); return }
    };
    let mut promote = PromoteCtxParams::new_graphics(h.client, h.chgrp);
    let mut gr_va = VA_GRCTX_BASE;
    for spec in compute_rm::GR_CTX_PROMOTE_ORDER {
        let sz = gr_info.size(spec.eng_idx);
        if sz == 0 || sz == u32::MAX { continue; }
        let map_bytes = (sz as usize).saturating_add(spec.extra_headroom as usize);
        let Some((_buf_cpu, buf_bus)) = dma.alloc_zeroed(map_bytes) else {
            log!("[nvidia.compute.failed] step=gr_ctx_alloc reason=pool_too_small buf_id={}", spec.buffer_id); return
        };
        let pages = (map_bytes + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
        for i in 0..pages {
            let off = (i * PAGE_SIZE_4K) as u64;
            if let Err(e) = mapper_map_static_4k(&mut mapper, gr_va + off, buf_bus + off) {
                log!("[nvidia.compute.failed] step=gr_ctx_map reason={:?} buf_id={}", e, spec.buffer_id); return
            }
        }
        let entry = if spec.initialize {
            PromoteCtxEntry::initialized(spec.buffer_id, buf_bus, gr_va, sz as u64)
        } else {
            PromoteCtxEntry::va_only(spec.buffer_id, gr_va)
        };
        if let Err(e) = promote.push(entry) {
            log!("[nvidia.compute.failed] step=promote_push reason={:?}", e); return
        }
        gr_va += GRCTX_VA_STRIDE;
    }

    fence(Ordering::SeqCst);
    if let Err(e) = compute_rm::bar0_invalidate_tlb(bar0, &mut Tsc, mapper.pd3_bus_addr()) {
        log!("[nvidia.compute.failed] step=tlb_pre_promote reason={:?}", e); return
    }
    if let Err(e) = s.promote_ctx(bar0, &mut Tsc, h.client, h.subdevice, &promote) {
        log!("[nvidia.compute.failed] step=promote_ctx reason={:?}", e); return
    }
    if let Err(e) = s.schedule_channel_group(bar0, &mut Tsc, h.client, h.chgrp, &GpFifoScheduleParams::enable()) {
        log!("[nvidia.compute.failed] step=schedule reason={:?}", e); return
    }
    let _ = s.invalidate_tlb(bar0, &mut Tsc, h.client, h.subdevice, &InvalidateTlbParams::new(h.client, h.device, h.vaspace));
    if let Err(e) = compute_rm::bar0_invalidate_tlb(bar0, &mut Tsc, mapper.pd3_bus_addr()) {
        log!("[nvidia.compute.failed] step=tlb_post_schedule reason={:?}", e); return
    }

    // Build pushbuffer: subc 1 compute init + subc 4 copy object + 0xC56F 64-bit semaphore release.
    let (pb_cmds, pb_sem) = pb_cpu.split_at_mut(SEM_OFFSET);
    let mut pb = PushBuf::new(pb_cmds);
    if let Err(e) = pb
        .init_compute_subchannel(
            pushbuf::SUBC_COMPUTE,
            GPU_SHMEM_WINDOW,
            GPU_LMEM_WINDOW,
            VA_LMEM,
            0x4_0000,
            0xff,
        )
        .and_then(|()| pb.set_object(pushbuf::SUBC_COPY, pushbuf::CLASS_AMPERE_DMA_COPY))
        .and_then(|()| pb.semaphore_release64(VA_PB + SEM_OFFSET as u64, SMOKE_SEQ, true))
        .and_then(|()| pb.non_stall_intr())
    {
        log!("[nvidia.compute.failed] step=pushbuf reason={:?}", e); return
    }
    let Some(gp_raw) = pb.gpfifo_entry(VA_PB, false).and_then(|e| e.encode_u64()) else {
        log!("[nvidia.compute.failed] step=gpfifo_entry reason=encode_failed"); return
    };

    // Submit GPFIFO[0], advance USERD.GP_PUT = 1, and ring the BAR0 doorbell.
    unsafe {
        core::ptr::write_volatile(gpfifo_cpu.as_mut_ptr() as *mut u64, gp_raw);
        fence(Ordering::Release);
        core::ptr::write_volatile(
            userd_cpu.as_mut_ptr().add(pushbuf::USERD_GP_PUT_OFFSET) as *mut u32,
            1u32,
        );
        fence(Ordering::Release);
    }
    bar0.write(pushbuf::BAR0_USERMODE_DOORBELL, token);

    // Poll coherent 64-bit semaphore with a bounded timeout.
    let sem_ptr = pb_sem.as_ptr() as *const u64;
    let mut observed = 0u64;
    for _ in 0..SEM_POLLS {
        fence(Ordering::Acquire);
        observed = unsafe { core::ptr::read_volatile(sem_ptr) };
        if observed >= SMOKE_SEQ {
            log!("[nvidia.compute.ready] token={:#x} sem={:#x}", token, observed);
            match ComputeSubmitRing::with_config(ComputeRingConfig {
                gpfifo_cpu,
                gpfifo_entries: GPFIFO_ENTRIES,
                userd_cpu,
                pb_cpu: ring_pb_cpu,
                pb_gpu_va: VA_RING_PB,
                qmd_cpu: ring_qmd_cpu,
                qmd_gpu_va: VA_RING_QMD,
                sem_cpu: ring_sem_cpu,
                sem_gpu_va: VA_RING_SEM,
                initial_gp_index: 1,
                initial_fence_seq: 0,
            }) {
                Ok(ring) => {
                    let gp_put = ring.gp_put();
                    let qmd_slots = ring.qmd_capacity();
                    let pt_used = mapper.used_pt_pages();
                    let pt_cap = mapper.capacity_pt_pages();
                    unsafe {
                        *core::ptr::addr_of_mut!(COMPUTE_RUNTIME) = Some(ComputeRuntime {
                            ring,
                            mapper,
                            session: s,
                            handles: h,
                            bar0: *bar0,
                            token,
                            _sm86_code_cpu: sm86_code_cpu,
                        });
                    }
                    log!(
                        "[nvidia.compute.ring.ready] gpfifo_entries={} pb_kib={} qmd_slots={} gp_put={}",
                        GPFIFO_ENTRIES,
                        RING_PB_BYTES >> 10,
                        qmd_slots,
                        gp_put
                    );
                    log!(
                        "[nvidia.compute.mapper.ready] va_base={:#x} va_limit={:#x} pt_used={} pt_cap={} sm86_code_va={:#x} sm86_code_kib={}",
                        n::GPU_DYNAMIC_SLAB_VA_BASE,
                        n::GPU_DYNAMIC_SLAB_VA_LIMIT,
                        pt_used,
                        pt_cap,
                        VA_SM86_CODE,
                        SM86_CODE_BYTES >> 10
                    );
                    if let Ok(k) = sm86_staged {
                        log!(
                            "[nvidia.compute.sm86] hello_va={:#x} copy_va={:#x} ozaki_idp4a_va={:#x} ozaki_imma_va={:#x} bytes={}",
                            k.hello_va,
                            k.copy_va,
                            k.ozaki_idp4a_va,
                            k.ozaki_imma_va,
                            k.total_bytes
                        );
                    }
                }
                Err(e) => {
                    log!("[nvidia.compute.ring.failed] reason={:?}", e);
                }
            }
            return;
        }
        Tsc.delay_us(10);
    }
    log!("[nvidia.compute.failed] step=sem_poll reason=timeout token={:#x} sem={:#x}", token, observed);
}

fn mapper_map_static_4k(
    mapper: &mut va_mapper::GpuVaMapper<'_>,
    va: u64,
    pa: u64,
) -> Result<(), va_mapper::SlabMapError> {
    mapper.map_static_4k_page(va, pa)
}

#[derive(Clone, Copy)]
struct Sm86KernelTable {
    hello_va: u64,
    copy_va: u64,
    ozaki_idp4a_va: u64,
    ozaki_imma_va: u64,
    total_bytes: usize,
}

#[inline(never)]
fn stage_sm86_kernels(code_cpu: &mut [u8], base_va: u64) -> Result<Sm86KernelTable, sex_gpu_nv::Error> {
    const OFF_HELLO: usize = 0x0000;
    const OFF_COPY: usize = 0x0200;
    const OFF_OZAKI_IDP4A: usize = 0x0400;
    const OFF_OZAKI_IMMA: usize = 0x0C00;

    {
        let k = sm86_sass::emit_smoke_hello_kernel();
        k.copy_into(&mut code_cpu[OFF_HELLO..OFF_COPY])?;
    }
    {
        let k = sm86_sass::emit_copy_check_kernel();
        k.copy_into(&mut code_cpu[OFF_COPY..OFF_OZAKI_IDP4A])?;
    }
    {
        let k = sm86_sass::emit_ozaki_int8_gemm_kernel();
        k.copy_into(&mut code_cpu[OFF_OZAKI_IDP4A..OFF_OZAKI_IMMA])?;
    }
    let imma_len = {
        let k = sm86_sass::emit_ozaki_imma_gemm_kernel();
        k.copy_into(&mut code_cpu[OFF_OZAKI_IMMA..])?
    };

    Ok(Sm86KernelTable {
        hello_va: base_va + OFF_HELLO as u64,
        copy_va: base_va + OFF_COPY as u64,
        ozaki_idp4a_va: base_va + OFF_OZAKI_IDP4A as u64,
        ozaki_imma_va: base_va + OFF_OZAKI_IMMA as u64,
        total_bytes: OFF_OZAKI_IMMA + imma_len,
    })
}
